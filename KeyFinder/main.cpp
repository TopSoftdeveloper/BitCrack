#include <stdio.h>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <map>
#include <exception>

#include "KeyFinder.h"
#include "AddressUtil.h"
#include "util.h"
#include "secp256k1.h"
#include "CmdParse.h"
#include "Logger.h"
#include "ConfigFile.h"
#include "ProgressCrypt.h"
#include "FoundCrypt.h"

#include "DeviceManager.h"

#ifdef BUILD_CUDA
#include "CudaKeySearchDevice.h"
#include "cudabridge.h"
#endif

#ifdef BUILD_OPENCL
#include "CLKeySearchDevice.h"
#endif

typedef struct {
    // startKey is the first key. We store it so that if the --continue
    // option is used, the correct progress is displayed. startKey and
    // nextKey are only equal at the very beginning. nextKey gets saved
    // in the checkpoint file.
    secp256k1::uint256 startKey = 1;
    secp256k1::uint256 nextKey = 1;

    // The last key to be checked
    secp256k1::uint256 endKey = secp256k1::N - 1;

    uint64_t statusInterval = 1800;
    uint64_t checkpointInterval = 60000;

    unsigned int threads = 0;
    unsigned int blocks = 0;
    unsigned int pointsPerThread = 0;
    
    int compression = PointCompressionType::COMPRESSED;
 
    std::vector<std::string> targets;

    std::string targetsFile = "";

    std::string checkpointFile = "";

    int device = 0;

    std::string resultsFile = "";

    uint64_t totalkeys = 0;
    unsigned int elapsed = 0;
    secp256k1::uint256 stride = 1;

    bool follow = false;
}RunConfig;

struct WorkInterval {
    secp256k1::uint256 start;
    secp256k1::uint256 end;
};

struct DeviceJob {
    DeviceManager::DeviceInfo info;
    secp256k1::uint256 startKey;
    secp256k1::uint256 endKey;
    secp256k1::uint256 nextKey;
    // Extra unfinished pieces for this GPU. The active piece is nextKey..endKey.
    std::vector<WorkInterval> pending;
    bool empty;
    double speed;
    uint64_t keysThisRun;
    uint64_t freeMemory;
    uint64_t deviceMemory;
    uint64_t targets;
    int launchBlocks;
    int launchThreads;
    int launchPoints;
    bool sliceActive;
    std::string error;

    DeviceJob()
        : empty(true), speed(0), keysThisRun(0), freeMemory(0), deviceMemory(0), targets(0),
          launchBlocks(0), launchThreads(0), launchPoints(0), sliceActive(false)
    {
    }
};

struct KeyspaceShare {
    secp256k1::uint256 start;
    secp256k1::uint256 end;
    bool empty;

    KeyspaceShare() : empty(true)
    {
    }
};

static RunConfig _config;

std::vector<DeviceManager::DeviceInfo> _devices;

static std::mutex _stateMutex;
static std::condition_variable _workCv;
static bool _stopSearch = false;
static std::vector<DeviceJob> _jobs;
static std::vector<KeyFinder *> _finders;
static thread_local int _jobIndex = -1;
static bool _optDevice = false;

struct SavedSlice {
    bool hasNext;
    bool hasEnd;
    secp256k1::uint256 next;
    secp256k1::uint256 end;
    std::vector<WorkInterval> queue;

    SavedSlice()
        : hasNext(false), hasEnd(false)
    {
    }
};

// Slices loaded from next{id}/end{id}. Legacy next.{id} lines without an end live in _checkpointLegacy.
static std::map<int, SavedSlice> _checkpointSlices;
static std::map<int, secp256k1::uint256> _checkpointLegacy;

bool writeCheckpointUnlocked(bool force);
bool rebalanceIdleDevices();

static uint64_t _lastUpdate = 0;
static uint64_t _runningTime = 0;
static uint64_t _startTime = 0;
// Sealed found1 ciphertext. Covered by the progress hash. Not a progress secret.
static std::string _foundRecord;

/**
* Callback when a target address is found. The record is sealed before it is stored.
*/
void resultCallback(KeySearchResult info)
{
	std::lock_guard<std::mutex> lock(_stateMutex);
	_stopSearch = true;

	std::string plain = "address=" + info.address + "\n";
	plain += "private=" + info.privateKey.toString(16) + "\n";
	plain += std::string("compressed=") + (info.compressed ? "yes" : "no") + "\n";
	plain += "public=" + info.publicKey.toString(info.compressed) + "\n";

	std::string sealed = foundSeal(plain);
	for(size_t i = 0; i < plain.size(); i++) {
		plain[i] = 0;
	}
	plain.clear();

	if(sealed.empty()) {
		Logger::log(LogLevel::Info, "Found key, but encryption failed");
	} else {
		_foundRecord = sealed;
		bool wroteProgress = false;
		if(writeCheckpointUnlocked(true)) {
			wroteProgress = true;
			Logger::log(LogLevel::Info, "Found key. Encrypted result written to '" + _config.checkpointFile + "'");
		}
		if(_config.resultsFile.length() != 0) {
			if(util::appendToFile(_config.resultsFile, sealed)) {
				if(!wroteProgress) {
					Logger::log(LogLevel::Info, "Found key. Encrypted result written to '" + _config.resultsFile + "'");
				}
			} else if(!wroteProgress) {
				Logger::log(LogLevel::Info, "Found key, but writing the encrypted result failed");
				Logger::log(LogLevel::Info, sealed);
			}
		} else if(!wroteProgress) {
			Logger::log(LogLevel::Info, sealed);
		}
	}

	for(size_t i = 0; i < _finders.size(); i++) {
		if(_finders[i] != NULL) {
			_finders[i]->stop();
		}
	}
}


/**
Callback to display progress
*/
static std::string formatSpeed(double speed)
{
	if(speed < 0.01) {
		return "< 0.01 MKey/s";
	}

	return util::format("%.2f", speed) + " MKey/s";
}

static void printJobLine(const DeviceJob &job, const std::string &totalStr, const std::string &timeStr, bool carriageReturn)
{
	std::string usedMemStr = util::format((job.deviceMemory - job.freeMemory) / (1024 * 1024));
	std::string totalMemStr = util::format(job.deviceMemory / (1024 * 1024));
	std::string targetStr = util::format(job.targets) + " target" + (job.targets > 1 ? "s" : "");

	std::string devName = util::format(job.info.id) + ":" + job.info.name;
	if(devName.length() > 24) {
		devName = devName.substr(0, 24);
	} else {
		devName += std::string(24 - devName.length(), ' ');
	}

	const char *formatStr = carriageReturn
		? "\r%s %s / %sMB | %s %s %s %s"
		: "%s %s/%sMB | %s %s %s %s\n";

	printf(formatStr, devName.c_str(), usedMemStr.c_str(), totalMemStr.c_str(), targetStr.c_str(), formatSpeed(job.speed).c_str(), totalStr.c_str(), timeStr.c_str());
}

void statusCallback(KeySearchStatus info)
{
	std::lock_guard<std::mutex> lock(_stateMutex);

	if(_jobIndex < 0 || _jobIndex >= (int)_jobs.size()) {
		return;
	}

	DeviceJob &job = _jobs[_jobIndex];
	job.nextKey = info.nextKey;
	job.speed = info.speed;
	job.keysThisRun = info.total;
	job.freeMemory = info.freeMemory;
	job.deviceMemory = info.deviceMemory;
	job.targets = info.targets;

	double combinedSpeed = 0;
	uint64_t combinedTotal = _config.totalkeys;
	for(size_t i = 0; i < _jobs.size(); i++) {
		combinedSpeed += _jobs[i].speed;
		combinedTotal += _jobs[i].keysThisRun;
	}

	std::string totalStr = "(" + util::formatThousands(combinedTotal) + " total)";
	std::string timeStr = "[" + util::formatSeconds((unsigned int)((_config.elapsed + (util::getSystemTime() - _startTime)) / 1000)) + "]";

	if(_jobs.size() == 1) {
		printJobLine(_jobs[0], totalStr, timeStr, !_config.follow);
	} else {
		printJobLine(job, totalStr, timeStr, false);
		printf("Combined                  %s %s %s\n", formatSpeed(combinedSpeed).c_str(), totalStr.c_str(), timeStr.c_str());
	}
	fflush(stdout);

	if(rebalanceIdleDevices()) {
		writeCheckpointUnlocked(true);
	}
	_workCv.notify_all();

	writeCheckpointUnlocked(false);
}

/**
 * Parses the start:end key pair. Possible values are:
 start
 start:end
 start:+offset
 :end
 :+offset
 */
bool parseKeyspace(const std::string &s, secp256k1::uint256 &start, secp256k1::uint256 &end)
{
    size_t pos = s.find(':');

    if(pos == std::string::npos) {
        start = secp256k1::uint256(s);
        end = secp256k1::N - 1;
    } else {
        std::string left = s.substr(0, pos);

        if(left.length() == 0) {
            start = secp256k1::uint256(1);
        } else {
            start = secp256k1::uint256(left);
        }

        std::string right = s.substr(pos + 1);

        if(right[0] == '+') {
            end = start + secp256k1::uint256(right.substr(1));
        } else {
            end = secp256k1::uint256(right);
        }
    }

    return true;
}

void usage()
{
    printf("BitCrack OPTIONS [TARGETS]\n");
    printf("Where TARGETS is one or more addresses\n\n");
	
    printf("--help                  Display this message\n");
    printf("-c, --compressed        Use compressed points\n");
    printf("-u, --uncompressed      Use Uncompressed points\n");
    printf("--compression  MODE     Specify compression where MODE is\n");
    printf("                          COMPRESSED or UNCOMPRESSED or BOTH\n");
    printf("-d, --device ID         Use device ID (default: every CUDA device)\n");
    printf("-b, --blocks N          N blocks\n");
    printf("-t, --threads N         N threads per block\n");
    printf("-p, --points N          N points per thread\n");
    printf("-i, --in FILE           Read addresses from FILE, one per line\n");
    printf("-o, --out FILE          Write keys to FILE\n");
    printf("-f, --follow            Follow text output\n");
    printf("--list-devices          List available devices\n");
    printf("--keyspace KEYSPACE     Specify the keyspace:\n");
    printf("                          START:END\n");
    printf("                          START:+COUNT\n");
    printf("                          START\n");
    printf("                          :END\n"); 
    printf("                          :+COUNT\n");
    printf("                        Where START, END, COUNT are in hex format\n");
    printf("--stride N              Increment by N keys at a time\n");
    printf("--share M/N             Divide the keyspace into N equal shares, process the Mth share\n");
    printf("--continue FILE         Save/load progress from FILE\n");
}


static KeySearchDevice *getDeviceContext(DeviceManager::DeviceInfo &device, int blocks, int threads, int pointsPerThread)
{
#ifdef BUILD_CUDA
    if(device.type == DeviceManager::DeviceType::CUDA) {
        return new CudaKeySearchDevice((int)device.physicalId, threads, pointsPerThread, blocks);
    }
#endif

#ifdef BUILD_OPENCL
    if(device.type == DeviceManager::DeviceType::OpenCL) {
        return new CLKeySearchDevice(device.physicalId, threads, pointsPerThread, blocks);
    }
#endif

    return NULL;
}

static void printDeviceList(const std::vector<DeviceManager::DeviceInfo> &devices)
{
    for(int i = 0; i < devices.size(); i++) {
        printf("ID:     %d\n", devices[i].id);
        printf("Name:   %s\n", devices[i].name.c_str());
        printf("Memory: %lluMB\n", (unsigned long long)(devices[i].memory / ((uint64_t)1024 * 1024)));
        printf("Compute units: %d\n", devices[i].computeUnits);
        printf("\n");
    }
}

bool readAddressesFromFile(const std::string &fileName, std::vector<std::string> &lines)
{
    if(fileName == "-") {
        return util::readLinesFromStream(std::cin, lines);
    } else {
        return util::readLinesFromStream(fileName, lines);
    }
}

int parseCompressionString(const std::string &s)
{
    std::string comp = util::toLower(s);

    if(comp == "both") {
        return PointCompressionType::BOTH;
    }

    if(comp == "compressed") {
        return PointCompressionType::COMPRESSED;
    }

    if(comp == "uncompressed") {
        return PointCompressionType::UNCOMPRESSED;
    }

    throw std::string("Invalid compression format: '" + s + "'");
}

static std::string getCompressionString(int mode)
{
    switch(mode) {
    case PointCompressionType::BOTH:
        return "both";
    case PointCompressionType::UNCOMPRESSED:
        return "uncompressed";
    case PointCompressionType::COMPRESSED:
        return "compressed";
    }

    throw std::string("Invalid compression setting '" + util::format(mode) + "'");
}

static int checkpointDeviceId(const DeviceManager::DeviceInfo &info)
{
    if(info.type == DeviceManager::DeviceType::CUDA) {
        return (int)info.physicalId;
    }
    return info.id;
}

bool writeCheckpointUnlocked(bool force)
{
    if(_config.checkpointFile.length() == 0) {
        return false;
    }

    uint64_t t = util::getSystemTime();
    bool due = (t - _lastUpdate) >= _config.checkpointInterval;
    if(!force && !due) {
        return false;
    }

    secp256k1::uint256 minNext = _config.endKey;
    bool haveNext = false;
    for(size_t i = 0; i < _jobs.size(); i++) {
        if(_jobs[i].empty || _jobs[i].nextKey.cmp(_jobs[i].endKey) > 0) {
            continue;
        }
        if(!haveNext || _jobs[i].nextKey.cmp(minNext) < 0) {
            minNext = _jobs[i].nextKey;
            haveNext = true;
        }
    }
    if(!haveNext) {
        minNext = _config.nextKey;
    }

    std::map<std::string, std::string> fields;
    std::string startEnc = progressEncrypt(_config.startKey.toString());
    std::string nextEnc = progressEncrypt(minNext.toString());
    std::string endEnc = progressEncrypt(_config.endKey.toString());
    if(startEnc.empty() || nextEnc.empty() || endEnc.empty()) {
        Logger::log(LogLevel::Error, "Could not encrypt progress.txt");
        return false;
    }
    fields["start"] = startEnc;
    fields["next"] = nextEnc;
    fields["end"] = endEnc;
    fields["elapsed"] = util::format(_config.elapsed + util::getSystemTime() - _startTime);
    fields["stride"] = _config.stride.toString();

    for(size_t i = 0; i < _jobs.size(); i++) {
        int id = checkpointDeviceId(_jobs[i].info);
        std::string idStr = util::format(id);
        std::string nextField = progressEncrypt(_jobs[i].nextKey.toString());
        std::string endField = progressEncrypt(_jobs[i].endKey.toString());
        if(nextField.empty() || endField.empty()) {
            Logger::log(LogLevel::Error, "Could not encrypt progress.txt");
            return false;
        }
        fields["next" + idStr] = nextField;
        fields["end" + idStr] = endField;
        if(!_jobs[i].pending.empty()) {
            std::string queue;
            for(size_t q = 0; q < _jobs[i].pending.size(); q++) {
                if(q > 0) {
                    queue += ",";
                }
                queue += _jobs[i].pending[q].start.toString();
                queue += ":";
                queue += _jobs[i].pending[q].end.toString();
            }
            std::string queueEnc = progressEncrypt(queue);
            if(queueEnc.empty()) {
                Logger::log(LogLevel::Error, "Could not encrypt progress.txt");
                return false;
            }
            fields["queue" + idStr] = queueEnc;
        }
        if(_jobs[i].launchBlocks > 0) {
            fields["blocks" + idStr] = util::format(_jobs[i].launchBlocks);
            fields["threads" + idStr] = util::format(_jobs[i].launchThreads);
            fields["points" + idStr] = util::format(_jobs[i].launchPoints);
        }
    }

    if(!_foundRecord.empty()) {
        fields["found"] = _foundRecord;
    }

    fields["hash"] = progressFileHash(fields);

    std::ofstream tmp(_config.checkpointFile, std::ios::out);
    tmp << "start=" << fields["start"] << std::endl;
    tmp << "next=" << fields["next"] << std::endl;
    tmp << "end=" << fields["end"] << std::endl;
    tmp << "elapsed=" << fields["elapsed"] << std::endl;
    tmp << "stride=" << fields["stride"] << std::endl;
    for(size_t i = 0; i < _jobs.size(); i++) {
        int id = checkpointDeviceId(_jobs[i].info);
        std::string idStr = util::format(id);
        tmp << "next" << idStr << "=" << fields["next" + idStr] << std::endl;
        tmp << "end" << idStr << "=" << fields["end" + idStr] << std::endl;
        if(fields.find("queue" + idStr) != fields.end()) {
            tmp << "queue" << idStr << "=" << fields["queue" + idStr] << std::endl;
        }
        if(fields.find("blocks" + idStr) != fields.end()) {
            tmp << "blocks" << idStr << "=" << fields["blocks" + idStr] << std::endl;
            tmp << "threads" << idStr << "=" << fields["threads" + idStr] << std::endl;
            tmp << "points" << idStr << "=" << fields["points" + idStr] << std::endl;
        }
    }
    if(fields.find("found") != fields.end()) {
        tmp << "found=" << fields["found"] << std::endl;
    }
    tmp << "hash=" << fields["hash"] << std::endl;
    tmp.close();

    if(due) {
        Logger::log(LogLevel::Info, "Checkpoint");
    }
    _lastUpdate = t;
    return true;
}

static bool parseTrailingDeviceId(const std::string &key, const std::string &prefix, int &id)
{
    if(key.size() <= prefix.size() || key.compare(0, prefix.size(), prefix) != 0) {
        return false;
    }

    std::string rest = key.substr(prefix.size());
    if(!rest.empty() && rest[0] == '.') {
        rest = rest.substr(1);
    }
    if(rest.empty()) {
        return false;
    }

    for(size_t i = 0; i < rest.size(); i++) {
        if(rest[i] < '0' || rest[i] > '9') {
            return false;
        }
    }

    try {
        id = (int)util::parseUInt32(rest);
    } catch(...) {
        return false;
    }

    return true;
}

static std::vector<WorkInterval> parseQueueValue(const std::string &value)
{
    std::vector<WorkInterval> out;
    size_t pos = 0;

    while(pos < value.size()) {
        size_t comma = value.find(',', pos);
        std::string part = value.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        pos = (comma == std::string::npos) ? value.size() : comma + 1;

        size_t colon = part.find(':');
        if(colon == std::string::npos || colon == 0 || colon + 1 >= part.size()) {
            continue;
        }

        try {
            WorkInterval iv;
            iv.start = secp256k1::uint256(part.substr(0, colon));
            iv.end = secp256k1::uint256(part.substr(colon + 1));
            if(iv.start.cmp(iv.end) <= 0) {
                out.push_back(iv);
            }
        } catch(...) {
        }
    }

    return out;
}

void readCheckpointFile()
{
    if(_config.checkpointFile.length() == 0) {
        return;
    }

    ConfigFileReader reader(_config.checkpointFile);

    if(!reader.exists()) {
        return;
    }

    Logger::log(LogLevel::Info, "Loading ' " + _config.checkpointFile + "'");

    std::map<std::string, ConfigFileEntry> entries = reader.read();
    std::map<std::string, std::string> fields;
    for(std::map<std::string, ConfigFileEntry>::iterator it = entries.begin(); it != entries.end(); ++it) {
        fields[it->first] = it->second.value;
    }

    if(fields.find("hash") == fields.end()) {
        throw std::string("progress.txt hash is missing");
    }
    if(!progressHashMatches(fields, fields["hash"])) {
        throw std::string("progress.txt was modified");
    }
    if(fields.find("start") == fields.end() || fields.find("next") == fields.end() || fields.find("end") == fields.end()) {
        throw std::string("progress.txt is missing start, next, or end");
    }

    for(std::map<std::string, std::string>::iterator it = fields.begin(); it != fields.end(); ++it) {
        if(!progressIsSecretField(it->first)) {
            continue;
        }
        std::string plain;
        if(!progressDecrypt(it->second, plain)) {
            throw std::string("progress.txt could not decrypt " + it->first);
        }
        it->second = plain;
    }

    _config.startKey = secp256k1::uint256(fields["start"]);
    _config.nextKey = secp256k1::uint256(fields["next"]);
    _config.endKey = secp256k1::uint256(fields["end"]);

    // blocks, threads, points, compression, and device in the file are ignored.
    // Launch size is chosen from the GPU. Compression stays at the CLI value,
    // which defaults to compressed.
    if(fields.find("elapsed") != fields.end()) {
        _config.elapsed = util::parseUInt32(fields["elapsed"]);
    }
    if(fields.find("stride") != fields.end()) {
        _config.stride = util::parseUInt64(fields["stride"]);
    }
    if(fields.find("found") != fields.end()) {
        _foundRecord = fields["found"];
    }

    _checkpointSlices.clear();
    _checkpointLegacy.clear();
    _config.totalkeys = 0;

    for(std::map<std::string, std::string>::iterator it = fields.begin(); it != fields.end(); ++it) {
        const std::string &key = it->first;
        int id = 0;
        if(parseTrailingDeviceId(key, "next", id)) {
            try {
                _checkpointSlices[id].next = secp256k1::uint256(it->second);
                _checkpointSlices[id].hasNext = true;
            } catch(...) {
            }
        } else if(parseTrailingDeviceId(key, "end", id)) {
            try {
                _checkpointSlices[id].end = secp256k1::uint256(it->second);
                _checkpointSlices[id].hasEnd = true;
            } catch(...) {
            }
        } else if(parseTrailingDeviceId(key, "queue", id)) {
            _checkpointSlices[id].queue = parseQueueValue(it->second);
        }
    }

    for(std::map<int, SavedSlice>::iterator it = _checkpointSlices.begin(); it != _checkpointSlices.end(); ) {
        if(it->second.hasNext && !it->second.hasEnd) {
            _checkpointLegacy[it->first] = it->second.next;
            std::map<int, SavedSlice>::iterator drop = it;
            ++it;
            _checkpointSlices.erase(drop);
        } else if(!it->second.hasNext || !it->second.hasEnd) {
            std::map<int, SavedSlice>::iterator drop = it;
            ++it;
            _checkpointSlices.erase(drop);
        } else {
            ++it;
        }
    }
}

static std::vector<DeviceManager::DeviceInfo> selectDevices()
{
    std::vector<DeviceManager::DeviceInfo> selected;

    if(_optDevice) {
        if(_config.device < 0 || _config.device >= (int)_devices.size()) {
            throw std::string("device " + util::format(_config.device) + " does not exist");
        }
        selected.push_back(_devices[_config.device]);
        return selected;
    }

    bool anyCuda = false;
    for(size_t i = 0; i < _devices.size(); i++) {
        if(_devices[i].type == DeviceManager::DeviceType::CUDA) {
            anyCuda = true;
            break;
        }
    }

    for(size_t i = 0; i < _devices.size(); i++) {
        if(anyCuda && _devices[i].type != DeviceManager::DeviceType::CUDA) {
            continue;
        }
        selected.push_back(_devices[i]);
    }

    return selected;
}

static void splitRange(const secp256k1::uint256 &rangeStart, const secp256k1::uint256 &rangeEnd, int count, std::vector<KeyspaceShare> &shares)
{
    shares.clear();
    shares.resize(count);

    if(count <= 0) {
        return;
    }

    if(rangeStart.cmp(rangeEnd) > 0) {
        for(int i = 0; i < count; i++) {
            shares[i].start = rangeStart;
            shares[i].end = rangeStart;
            shares[i].empty = true;
        }
        return;
    }

    secp256k1::uint256 numKeys = rangeEnd.sub(rangeStart).add(1);
    secp256k1::uint256 diff = numKeys.mod((uint32_t)count);
    secp256k1::uint256 aligned = numKeys.sub(diff);
    secp256k1::uint256 shareSize = aligned.div((uint32_t)count);

    for(int i = 0; i < count; i++) {
        secp256k1::uint256 startPos = rangeStart.add(shareSize.mul((uint32_t)i));
        shares[i].start = startPos;

        bool last = (i == count - 1);
        if(!last && shareSize.isZero()) {
            shares[i].end = startPos;
            shares[i].empty = true;
            continue;
        }

        if(!last) {
            secp256k1::uint256 endPos = rangeStart.add(shareSize.mul((uint32_t)(i + 1))).sub(1);
            if(startPos.cmp(endPos) > 0) {
                shares[i].end = startPos;
                shares[i].empty = true;
            } else {
                shares[i].end = endPos;
                shares[i].empty = false;
            }
        } else {
            shares[i].end = rangeEnd;
            shares[i].empty = startPos.cmp(rangeEnd) > 0;
        }
    }
}

static uint64_t deviceWeight(const DeviceManager::DeviceInfo &info)
{
    uint64_t sms = info.computeUnits > 0 ? (uint64_t)info.computeUnits : 1;
    uint64_t cores = 1;
    uint64_t clock = 1;

    if(info.type == DeviceManager::DeviceType::CUDA) {
        cores = info.cudaCores > 0 ? (uint64_t)info.cudaCores : 1;
        clock = info.clockKHz > 0 ? (uint64_t)info.clockKHz : 1;
    }

    return sms * cores * clock;
}

static uint32_t scaleWeights(const std::vector<uint64_t> &weights, std::vector<uint32_t> &scaled)
{
    scaled.assign(weights.size(), 1);
    if(weights.empty()) {
        return 1;
    }

    uint64_t sum = 0;
    for(size_t i = 0; i < weights.size(); i++) {
        uint64_t w = weights[i] == 0 ? 1 : weights[i];
        sum += w;
    }
    if(sum == 0) {
        sum = 1;
    }

    uint64_t divisor = 1;
    if(sum > 0xffffffffull) {
        divisor = (sum + 0xffffffffull - 1) / 0xffffffffull;
    }

    uint64_t total = 0;
    for(size_t i = 0; i < weights.size(); i++) {
        uint64_t w = weights[i] == 0 ? 1 : weights[i];
        uint64_t piece = w / divisor;
        if(piece == 0) {
            piece = 1;
        }
        if(piece > 0xffffffffull) {
            piece = 0xffffffffull;
        }
        scaled[i] = (uint32_t)piece;
        total += piece;
    }

    while(total > 0xffffffffull) {
        uint64_t next = 0;
        bool reduced = false;
        for(size_t i = 0; i < scaled.size(); i++) {
            if(scaled[i] > 1) {
                scaled[i] = scaled[i] / 2;
                if(scaled[i] == 0) {
                    scaled[i] = 1;
                }
                reduced = true;
            }
            next += scaled[i];
        }
        total = next;
        if(!reduced) {
            break;
        }
    }

    if(total == 0) {
        scaled[0] = 1;
        total = 1;
    }

    return (uint32_t)total;
}

static bool intervalLess(const WorkInterval &a, const WorkInterval &b)
{
    int cmp = a.start.cmp(b.start);
    if(cmp == 0) {
        return a.end.cmp(b.end) < 0;
    }
    return cmp < 0;
}

static secp256k1::uint256 intervalSize(const WorkInterval &iv)
{
    return iv.end.sub(iv.start).add(1);
}

static std::vector<WorkInterval> normalizeIntervals(std::vector<WorkInterval> items)
{
    std::sort(items.begin(), items.end(), intervalLess);

    std::vector<WorkInterval> out;
    for(size_t i = 0; i < items.size(); i++) {
        if(items[i].start.cmp(items[i].end) > 0) {
            continue;
        }
        if(out.empty()) {
            out.push_back(items[i]);
            continue;
        }

        WorkInterval &back = out.back();
        secp256k1::uint256 nextAfter = back.end.add(1);
        if(items[i].start.cmp(nextAfter) <= 0) {
            if(items[i].end.cmp(back.end) > 0) {
                back.end = items[i].end;
            }
        } else {
            out.push_back(items[i]);
        }
    }

    return out;
}

static void distributeIntervals(std::vector<WorkInterval> pending, const std::vector<uint64_t> &weights, std::vector<std::vector<WorkInterval> > &out)
{
    int count = (int)weights.size();
    out.clear();
    out.resize(count);

    if(count <= 0) {
        return;
    }

    pending = normalizeIntervals(pending);

    secp256k1::uint256 total(0);
    for(size_t i = 0; i < pending.size(); i++) {
        total = total.add(intervalSize(pending[i]));
    }
    if(total.isZero()) {
        return;
    }

    std::vector<uint32_t> scaled;
    uint32_t scaleSum = scaleWeights(weights, scaled);
    secp256k1::uint256 consumed(0);

    for(int i = 0; i < count; i++) {
        secp256k1::uint256 remain = total.sub(consumed);
        secp256k1::uint256 quota = remain;
        if(i + 1 < count) {
            quota = total.mul(scaled[i]).div(scaleSum);
            if(quota.cmp(remain) > 0) {
                quota = remain;
            }
        }

        secp256k1::uint256 taken(0);
        while(!quota.isZero() && !pending.empty()) {
            WorkInterval &iv = pending[0];
            secp256k1::uint256 size = intervalSize(iv);
            if(size.cmp(quota) <= 0) {
                out[i].push_back(iv);
                quota = quota.sub(size);
                taken = taken.add(size);
                pending.erase(pending.begin());
            } else {
                WorkInterval piece;
                piece.start = iv.start;
                piece.end = iv.start.add(quota).sub(1);
                out[i].push_back(piece);
                iv.start = piece.end.add(1);
                taken = taken.add(quota);
                quota = secp256k1::uint256(0);
            }
        }

        consumed = consumed.add(taken);
    }
}

static void setJobIdle(DeviceJob &job)
{
    secp256k1::uint256 maxValue = secp256k1::uint256(0).sub(1);
    job.pending.clear();
    job.empty = true;
    job.startKey = _config.startKey;
    if(_config.startKey.cmp(maxValue) == 0) {
        job.nextKey = _config.startKey;
        job.endKey = _config.startKey.sub(1);
    } else {
        job.endKey = _config.startKey;
        job.nextKey = _config.startKey.add(1);
    }
}

static void setJobFromParts(DeviceJob &job, const std::vector<WorkInterval> &parts)
{
    job.pending.clear();

    std::vector<WorkInterval> usable;
    for(size_t i = 0; i < parts.size(); i++) {
        if(parts[i].start.cmp(parts[i].end) <= 0) {
            usable.push_back(parts[i]);
        }
    }

    if(usable.empty()) {
        setJobIdle(job);
        return;
    }

    job.startKey = usable[0].start;
    job.nextKey = usable[0].start;
    job.endKey = usable[0].end;
    job.empty = false;
    for(size_t i = 1; i < usable.size(); i++) {
        job.pending.push_back(usable[i]);
    }
}

static void setJobFromSaved(DeviceJob &job, const SavedSlice &saved)
{
    job.pending = saved.queue;
    job.startKey = saved.next;
    job.nextKey = saved.next;
    job.endKey = saved.end;

    if(saved.next.cmp(saved.end) > 0) {
        if(!job.pending.empty()) {
            WorkInterval iv = job.pending[0];
            job.pending.erase(job.pending.begin());
            job.startKey = iv.start;
            job.nextKey = iv.start;
            job.endKey = iv.end;
            job.empty = false;
        } else {
            job.empty = true;
        }
    } else {
        job.empty = false;
    }
}

static bool deviceIsSelected(const std::vector<DeviceManager::DeviceInfo> &selected, int id)
{
    for(size_t i = 0; i < selected.size(); i++) {
        if(checkpointDeviceId(selected[i]) == id) {
            return true;
        }
    }
    return false;
}

static bool sameDeviceSet(const std::vector<DeviceManager::DeviceInfo> &selected)
{
    if(_checkpointSlices.empty() || _checkpointSlices.size() != selected.size()) {
        return false;
    }

    for(size_t i = 0; i < selected.size(); i++) {
        if(_checkpointSlices.find(checkpointDeviceId(selected[i])) == _checkpointSlices.end()) {
            return false;
        }
    }

    for(std::map<int, SavedSlice>::iterator it = _checkpointSlices.begin(); it != _checkpointSlices.end(); ++it) {
        if(!deviceIsSelected(selected, it->first)) {
            return false;
        }
    }

    return true;
}

static bool legacyDeviceSet(const std::vector<DeviceManager::DeviceInfo> &selected)
{
    if(!_checkpointSlices.empty() || _checkpointLegacy.empty() || _checkpointLegacy.size() != selected.size()) {
        return false;
    }

    for(size_t i = 0; i < selected.size(); i++) {
        if(_checkpointLegacy.find(checkpointDeviceId(selected[i])) == _checkpointLegacy.end()) {
            return false;
        }
    }

    for(std::map<int, secp256k1::uint256>::iterator it = _checkpointLegacy.begin(); it != _checkpointLegacy.end(); ++it) {
        if(!deviceIsSelected(selected, it->first)) {
            return false;
        }
    }

    return true;
}

static void logJobSlice(const DeviceJob &job, uint64_t weight)
{
    std::string msg = "GPU " + util::format(checkpointDeviceId(job.info)) + " " + job.info.name
        + " weight " + util::format(weight);

    if(job.empty || job.nextKey.cmp(job.endKey) > 0) {
        msg += " idle";
    } else {
        secp256k1::uint256 nextKey = job.nextKey;
        secp256k1::uint256 endKey = job.endKey;
        msg += " " + nextKey.toString() + " : " + endKey.toString();
    }

    if(!job.pending.empty()) {
        msg += " +" + util::format((uint32_t)job.pending.size()) + " more";
    }

    Logger::log(LogLevel::Info, msg);
}

static secp256k1::uint256 minShareSpan()
{
    return secp256k1::uint256((uint64_t)0x100000000ULL);
}

static bool jobHasActive(const DeviceJob &job)
{
    return !job.empty && job.nextKey.cmp(job.endKey) <= 0;
}

static bool jobHasWork(const DeviceJob &job)
{
    if(jobHasActive(job)) {
        return true;
    }
    for(size_t i = 0; i < job.pending.size(); i++) {
        if(job.pending[i].start.cmp(job.pending[i].end) <= 0) {
            return true;
        }
    }
    return false;
}

static secp256k1::uint256 activeSpan(const DeviceJob &job)
{
    if(!jobHasActive(job)) {
        return secp256k1::uint256(0);
    }
    return job.endKey.sub(job.nextKey).add(1);
}

static int largestPendingIndex(const DeviceJob &job, secp256k1::uint256 &spanOut)
{
    int best = -1;
    spanOut = secp256k1::uint256(0);
    for(size_t i = 0; i < job.pending.size(); i++) {
        if(job.pending[i].start.cmp(job.pending[i].end) > 0) {
            continue;
        }
        secp256k1::uint256 span = intervalSize(job.pending[i]);
        if(best < 0 || span.cmp(spanOut) > 0) {
            best = (int)i;
            spanOut = span;
        }
    }
    return best;
}

// The active cursor is safe to split once the finder is running on this thread,
// or before a slice has been handed to a finder.
static bool donorRangeIsStable(int donor)
{
    if(!_jobs[donor].sliceActive) {
        return true;
    }
    return _jobIndex == donor && donor < (int)_finders.size() && _finders[donor] != NULL;
}

static secp256k1::uint256 offerableSpan(int donor)
{
    secp256k1::uint256 span(0);
    if(donorRangeIsStable(donor)) {
        span = activeSpan(_jobs[donor]);
    }
    secp256k1::uint256 pending(0);
    largestPendingIndex(_jobs[donor], pending);
    if(pending.cmp(span) > 0) {
        return pending;
    }
    return span;
}

static secp256k1::uint256 potentialSpan(int donor)
{
    secp256k1::uint256 span = activeSpan(_jobs[donor]);
    secp256k1::uint256 pending(0);
    largestPendingIndex(_jobs[donor], pending);
    if(pending.cmp(span) > 0) {
        return pending;
    }
    return span;
}

static void assignInterval(DeviceJob &job, const secp256k1::uint256 &start, const secp256k1::uint256 &end)
{
    job.pending.clear();
    job.startKey = start;
    job.nextKey = start;
    job.endKey = end;
    job.empty = false;
}

static secp256k1::uint256 weightedPrefix(const secp256k1::uint256 &span, uint64_t keepWeight, uint64_t takeWeight)
{
    std::vector<uint64_t> weights;
    weights.push_back(keepWeight == 0 ? 1 : keepWeight);
    weights.push_back(takeWeight == 0 ? 1 : takeWeight);
    std::vector<uint32_t> scaled;
    uint32_t sum = scaleWeights(weights, scaled);
    secp256k1::uint256 prefix = span.div(sum).mul(scaled[0]);
    if(prefix.isZero()) {
        prefix = secp256k1::uint256(1);
    }
    if(prefix.cmp(span) >= 0) {
        prefix = span.sub(1);
    }
    return prefix;
}

static void logHelp(int idle, int donor, const secp256k1::uint256 &start, const secp256k1::uint256 &end)
{
    secp256k1::uint256 from = start;
    secp256k1::uint256 to = end;
    Logger::log(LogLevel::Info, "GPU " + util::format(checkpointDeviceId(_jobs[idle].info))
        + " helping GPU " + util::format(checkpointDeviceId(_jobs[donor].info))
        + " " + from.toString() + " : " + to.toString());
}

static bool splitActive(int donor, int idle)
{
    DeviceJob &src = _jobs[donor];
    secp256k1::uint256 span = activeSpan(src);
    if(span.cmp(minShareSpan()) <= 0) {
        return false;
    }

    secp256k1::uint256 prefix = weightedPrefix(span, deviceWeight(src.info), deviceWeight(_jobs[idle].info));
    secp256k1::uint256 idleStart = src.nextKey.add(prefix);
    secp256k1::uint256 donorEnd = idleStart.sub(1);
    secp256k1::uint256 idleEnd = src.endKey;
    src.endKey = donorEnd;
    assignInterval(_jobs[idle], idleStart, idleEnd);

    if(src.sliceActive && donor < (int)_finders.size() && _finders[donor] != NULL) {
        _finders[donor]->stop();
    }

    logHelp(idle, donor, idleStart, idleEnd);
    return true;
}

static bool movePending(int donor, int idle)
{
    secp256k1::uint256 span(0);
    int index = largestPendingIndex(_jobs[donor], span);
    if(index < 0 || span.cmp(minShareSpan()) <= 0) {
        return false;
    }

    WorkInterval iv = _jobs[donor].pending[index];
    _jobs[donor].pending.erase(_jobs[donor].pending.begin() + index);
    assignInterval(_jobs[idle], iv.start, iv.end);
    logHelp(idle, donor, iv.start, iv.end);
    return true;
}

static int pickDonor(int idle)
{
    int best = -1;
    secp256k1::uint256 bestSpan(0);
    for(size_t i = 0; i < _jobs.size(); i++) {
        if((int)i == idle || !_jobs[i].error.empty()) {
            continue;
        }
        secp256k1::uint256 span = offerableSpan((int)i);
        if(span.cmp(minShareSpan()) <= 0) {
            continue;
        }
        if(best < 0 || span.cmp(bestSpan) > 0) {
            best = (int)i;
            bestSpan = span;
        }
    }
    return best;
}

static bool giveWork(int donor, int idle)
{
    secp256k1::uint256 span(0);
    if(donorRangeIsStable(donor)) {
        span = activeSpan(_jobs[donor]);
    }
    secp256k1::uint256 pending(0);
    largestPendingIndex(_jobs[donor], pending);
    if(span.cmp(minShareSpan()) > 0 && span.cmp(pending) >= 0) {
        return splitActive(donor, idle);
    }
    if(pending.cmp(minShareSpan()) > 0) {
        return movePending(donor, idle);
    }
    return false;
}

bool rebalanceIdleDevices()
{
    if(_stopSearch) {
        return false;
    }

    bool changed = false;
    bool progress = true;
    while(progress) {
        progress = false;
        for(size_t idle = 0; idle < _jobs.size(); idle++) {
            if(!_jobs[idle].error.empty() || jobHasWork(_jobs[idle])) {
                continue;
            }
            int donor = pickDonor((int)idle);
            if(donor < 0) {
                continue;
            }
            if(giveWork(donor, (int)idle)) {
                changed = true;
                progress = true;
            }
        }
    }
    return changed;
}

static bool otherDevicesHaveWork(int self)
{
    for(size_t i = 0; i < _jobs.size(); i++) {
        if((int)i == self || !_jobs[i].error.empty()) {
            continue;
        }
        if(_jobs[i].sliceActive || jobHasWork(_jobs[i])) {
            return true;
        }
    }
    return false;
}

static bool hasShareableWork(int self)
{
    for(size_t i = 0; i < _jobs.size(); i++) {
        if((int)i == self || !_jobs[i].error.empty()) {
            continue;
        }
        if(potentialSpan((int)i).cmp(minShareSpan()) > 0) {
            return true;
        }
    }
    return false;
}

static bool waitForSharedWork(std::unique_lock<std::mutex> &lock, int self)
{
    while(!_stopSearch) {
        if(rebalanceIdleDevices()) {
            writeCheckpointUnlocked(true);
            _workCv.notify_all();
        }
        if(jobHasWork(_jobs[self])) {
            return true;
        }
        if(!otherDevicesHaveWork(self) || !hasShareableWork(self)) {
            return false;
        }
        for(size_t i = 0; i < _finders.size(); i++) {
            if((int)i != self && _finders[i] != NULL) {
                _finders[i]->requestHelp();
            }
        }
        _workCv.wait(lock);
    }
    return false;
}

struct FinderRegistration {
    int index;
    KeyFinder *finder;

    FinderRegistration(int idx, KeyFinder *f) : index(idx), finder(f)
    {
        std::lock_guard<std::mutex> lock(_stateMutex);
        _finders[index] = finder;
        _workCv.notify_all();
    }

    ~FinderRegistration()
    {
        std::lock_guard<std::mutex> lock(_stateMutex);
        if(index >= 0 && index < (int)_finders.size() && _finders[index] == finder) {
            _finders[index] = NULL;
        }
        _workCv.notify_all();
    }
};

static void runDevice(int index)
{
    _jobIndex = index;
    KeySearchDevice *device = NULL;

    try {
        DeviceJob &job = _jobs[index];

        int blocks = (int)_config.blocks;
        int threads = (int)_config.threads;
        int points = (int)_config.pointsPerThread;

        if(_config.blocks > 0x7fffffffu) {
            blocks = 0x7fffffff;
        }
        if(_config.threads > 0x7fffffffu) {
            threads = 0x7fffffff;
        }
        if(_config.pointsPerThread > 0x7fffffffu) {
            points = 0x7fffffff;
        }

#ifdef BUILD_CUDA
        if(job.info.type == DeviceManager::DeviceType::CUDA) {
            std::string fitErr;
            if(!fitLaunchConfig((int)job.info.physicalId, blocks, threads, points, fitErr)) {
                throw KeySearchException(fitErr);
            }
        } else
#endif
        {
            if(blocks == 0) {
                blocks = 32;
            }
            if(threads == 0) {
                threads = 256;
            }
            if(points == 0) {
                points = 128;
            }
            if(threads % 32 != 0) {
                threads = (threads / 32) * 32;
            }
            if(threads < 32) {
                throw KeySearchException("The number of threads must be a multiple of 32");
            }
            Logger::log(LogLevel::Info, job.info.name + " launch: "
                + util::format(blocks) + " blocks, "
                + util::format(threads) + " threads, "
                + util::format(points) + " points");
        }

        {
            std::lock_guard<std::mutex> lock(_stateMutex);
            job.launchBlocks = blocks;
            job.launchThreads = threads;
            job.launchPoints = points;
        }

        while(true) {
            secp256k1::uint256 sliceNext;
            secp256k1::uint256 sliceEnd;
            {
                std::unique_lock<std::mutex> lock(_stateMutex);
                if(_stopSearch) {
                    break;
                }
                while(!jobHasWork(job)) {
                    if(!waitForSharedWork(lock, index)) {
                        job.empty = true;
                        Logger::log(LogLevel::Info, "GPU " + util::format(checkpointDeviceId(job.info)) + " has no keys left in its range");
                        _workCv.notify_all();
                        break;
                    }
                }
                if(_stopSearch || !jobHasWork(job)) {
                    break;
                }
                if(!jobHasActive(job)) {
                    WorkInterval iv = job.pending[0];
                    job.pending.erase(job.pending.begin());
                    assignInterval(job, iv.start, iv.end);
                }
                job.sliceActive = true;
                sliceNext = job.nextKey;
                sliceEnd = job.endKey;
            }

            Logger::log(LogLevel::Info, "GPU " + util::format(checkpointDeviceId(job.info)) + " " + job.info.name
                + " " + sliceNext.toString() + " : " + sliceEnd.toString());

            device = getDeviceContext(job.info, blocks, threads, points);
            if(device == NULL) {
                throw KeySearchException("No implementation for this device");
            }

            bool keepGoing = false;
            {
                KeyFinder finder(sliceNext, sliceEnd, _config.compression, device, _config.stride);
                finder.setResultCallback(resultCallback);
                finder.setStatusCallback(statusCallback);
                finder.setStatusInterval(_config.statusInterval);

                FinderRegistration registration(index, &finder);

                finder.init();

                if(!_config.targetsFile.empty()) {
                    finder.setTargets(_config.targetsFile);
                } else {
                    finder.setTargets(_config.targets);
                }

                finder.run();

                std::lock_guard<std::mutex> lock(_stateMutex);
                job.sliceActive = false;
                job.nextKey = finder.getNextKey();
                bool reachedEnd = job.nextKey.cmp(sliceEnd) >= 0;
                bool shrunk = job.endKey.cmp(sliceEnd) < 0;
                keepGoing = !_stopSearch && (reachedEnd || shrunk);
                writeCheckpointUnlocked(true);
                _workCv.notify_all();
            }

            delete device;
            device = NULL;

            if(!keepGoing) {
                break;
            }
        }
    } catch(KeySearchException &ex) {
        std::lock_guard<std::mutex> lock(_stateMutex);
        _jobs[index].sliceActive = false;
        _jobs[index].error = ex.msg;
        _workCv.notify_all();
        Logger::log(LogLevel::Error, "GPU " + util::format(_jobs[index].info.id) + ": " + ex.msg);
    } catch(std::string &err) {
        std::lock_guard<std::mutex> lock(_stateMutex);
        _jobs[index].sliceActive = false;
        _jobs[index].error = err;
        _workCv.notify_all();
        Logger::log(LogLevel::Error, "GPU " + util::format(_jobs[index].info.id) + ": " + err);
    } catch(const std::exception &ex) {
        std::lock_guard<std::mutex> lock(_stateMutex);
        _jobs[index].sliceActive = false;
        _jobs[index].error = ex.what();
        _workCv.notify_all();
        Logger::log(LogLevel::Error, "GPU " + util::format(_jobs[index].info.id) + ": " + ex.what());
    } catch(...) {
        std::lock_guard<std::mutex> lock(_stateMutex);
        _jobs[index].sliceActive = false;
        _jobs[index].error = "unknown error";
        _workCv.notify_all();
        Logger::log(LogLevel::Error, "GPU " + util::format(_jobs[index].info.id) + ": unknown error");
    }

    delete device;
}

int run()
{
    try {
        std::vector<DeviceManager::DeviceInfo> selected = selectDevices();
        if(selected.empty()) {
            Logger::log(LogLevel::Error, "No devices available");
            return 1;
        }

        std::vector<uint64_t> weights;
        weights.reserve(selected.size());
        for(size_t i = 0; i < selected.size(); i++) {
            weights.push_back(deviceWeight(selected[i]));
        }

        _jobs.clear();
        _jobs.resize(selected.size());
        _finders.assign(selected.size(), (KeyFinder *)NULL);

        for(size_t i = 0; i < selected.size(); i++) {
            DeviceJob &job = _jobs[i];
            job.info = selected[i];
            job.speed = 0;
            job.keysThisRun = 0;
            job.freeMemory = job.info.memory;
            job.deviceMemory = job.info.memory;
            job.targets = 0;
            job.error.clear();
        }

        if(sameDeviceSet(selected)) {
            Logger::log(LogLevel::Info, "Resuming per-device slices");
            for(size_t i = 0; i < selected.size(); i++) {
                int id = checkpointDeviceId(selected[i]);
                setJobFromSaved(_jobs[i], _checkpointSlices[id]);
            }
        } else if(!_checkpointSlices.empty()) {
            Logger::log(LogLevel::Info, "GPU set changed; splitting unfinished keys by device speed");
            std::vector<WorkInterval> unfinished;
            for(std::map<int, SavedSlice>::iterator it = _checkpointSlices.begin(); it != _checkpointSlices.end(); ++it) {
                if(it->second.next.cmp(it->second.end) <= 0) {
                    WorkInterval iv;
                    iv.start = it->second.next;
                    iv.end = it->second.end;
                    unfinished.push_back(iv);
                }
                for(size_t q = 0; q < it->second.queue.size(); q++) {
                    unfinished.push_back(it->second.queue[q]);
                }
            }
            std::vector<std::vector<WorkInterval> > parts;
            distributeIntervals(unfinished, weights, parts);
            for(size_t i = 0; i < selected.size(); i++) {
                setJobFromParts(_jobs[i], parts[i]);
            }
        } else if(legacyDeviceSet(selected)) {
            Logger::log(LogLevel::Info, "Resuming legacy checkpoint");
            std::vector<KeyspaceShare> shares;
            splitRange(_config.startKey, _config.endKey, (int)selected.size(), shares);
            for(size_t i = 0; i < selected.size(); i++) {
                DeviceJob &job = _jobs[i];
                job.startKey = shares[i].start;
                job.endKey = shares[i].end;
                job.nextKey = shares[i].start;
                job.empty = shares[i].empty;
                job.pending.clear();

                std::map<int, secp256k1::uint256>::iterator it = _checkpointLegacy.find(checkpointDeviceId(job.info));
                if(it != _checkpointLegacy.end() && !job.empty) {
                    if(it->second.cmp(job.endKey) > 0) {
                        job.nextKey = it->second;
                        job.empty = true;
                    } else if(it->second.cmp(job.startKey) > 0) {
                        job.nextKey = it->second;
                    }
                }
            }
        } else {
            Logger::log(LogLevel::Info, "Splitting " + _config.startKey.toString() + " : " + _config.endKey.toString() + " by device speed");
            std::vector<WorkInterval> whole;
            if(_config.startKey.cmp(_config.endKey) <= 0) {
                WorkInterval iv;
                iv.start = _config.startKey;
                iv.end = _config.endKey;
                whole.push_back(iv);
            }
            std::vector<std::vector<WorkInterval> > parts;
            distributeIntervals(whole, weights, parts);
            for(size_t i = 0; i < selected.size(); i++) {
                setJobFromParts(_jobs[i], parts[i]);
            }
        }

        bool haveNext = false;
        secp256k1::uint256 minNext = _config.endKey;
        for(size_t i = 0; i < _jobs.size(); i++) {
            logJobSlice(_jobs[i], weights[i]);
            if(_jobs[i].empty || _jobs[i].nextKey.cmp(_jobs[i].endKey) > 0) {
                continue;
            }
            if(!haveNext || _jobs[i].nextKey.cmp(minNext) < 0) {
                minNext = _jobs[i].nextKey;
                haveNext = true;
            }
        }
        if(haveNext) {
            _config.nextKey = minNext;
        }

        Logger::log(LogLevel::Info, "Compression: " + getCompressionString(_config.compression));
        Logger::log(LogLevel::Info, "Range start: " + _config.startKey.toString());
        Logger::log(LogLevel::Info, "Range end:   " + _config.endKey.toString());
        Logger::log(LogLevel::Info, "Counting by: " + _config.stride.toString());
        Logger::log(LogLevel::Info, "Using " + util::format((uint32_t)selected.size()) + " device" + (selected.size() == 1 ? "" : "s"));

        _lastUpdate = util::getSystemTime();
        _startTime = util::getSystemTime();

        std::vector<std::thread> workers;
        for(size_t i = 0; i < selected.size(); i++) {
            workers.push_back(std::thread(runDevice, (int)i));
        }
        for(size_t i = 0; i < workers.size(); i++) {
            workers[i].join();
        }

        {
            std::lock_guard<std::mutex> lock(_stateMutex);
            writeCheckpointUnlocked(true);
        }

        for(size_t i = 0; i < _jobs.size(); i++) {
            if(_jobs[i].error.length() != 0) {
                return 1;
            }
        }
    } catch(std::string &err) {
        Logger::log(LogLevel::Error, err);
        return 1;
    } catch(KeySearchException &ex) {
        Logger::log(LogLevel::Error, ex.msg);
        return 1;
    }

    return 0;
}

/**
 * Parses a string in the form of x/y
 */
bool parseShare(const std::string &s, uint32_t &idx, uint32_t &total)
{
    size_t pos = s.find('/');
    if(pos == std::string::npos) {
        return false;
    }

    try {
        idx = util::parseUInt32(s.substr(0, pos));
    } catch(...) {
        return false;
    }

    try {
        total = util::parseUInt32(s.substr(pos + 1));
    } catch(...) {
        return false;
    }

    if(idx == 0 || total == 0) {
        return false;
    }

    if(idx > total) {
        return false;
    }

    return true;
}

int main(int argc, char **argv)
{
	bool optCompressed = false;
	bool optUncompressed = false;
    bool listDevices = false;
    bool optShares = false;
    bool optThreads = false;
    bool optBlocks = false;
    bool optPoints = false;

    uint32_t shareIdx = 0;
    uint32_t numShares = 0;

    // Catch --help first
    for(int i = 1; i < argc; i++) {
        if(std::string(argv[i]) == "--help") {
            usage();
            return 0;
        }
    }

    // Check for supported devices
    try {
        _devices = DeviceManager::getDevices();

        if(_devices.size() == 0) {
            Logger::log(LogLevel::Error, "No devices available");
            return 1;
        }
    } catch(DeviceManager::DeviceManagerException ex) {
        Logger::log(LogLevel::Error, "Error detecting devices: " + ex.msg);
        return 1;
    }

    // Check for arguments
	if(argc == 1) {
		usage();
		return 0;
	}


	CmdParse parser;
	parser.add("-d", "--device", true);
	parser.add("-t", "--threads", true);
	parser.add("-b", "--blocks", true);
	parser.add("-p", "--points", true);
	parser.add("-d", "--device", true);
	parser.add("-c", "--compressed", false);
	parser.add("-u", "--uncompressed", false);
    parser.add("", "--compression", true);
	parser.add("-i", "--in", true);
	parser.add("-o", "--out", true);
    parser.add("-f", "--follow", false);
    parser.add("", "--list-devices", false);
    parser.add("", "--keyspace", true);
    parser.add("", "--continue", true);
    parser.add("", "--share", true);
    parser.add("", "--stride", true);

    try {
        parser.parse(argc, argv);
    } catch(std::string err) {
        Logger::log(LogLevel::Error, "Error: " + err);
        return 1;
    }

    std::vector<OptArg> args = parser.getArgs();

	for(unsigned int i = 0; i < args.size(); i++) {
		OptArg optArg = args[i];
		std::string opt = args[i].option;

		try {
			if(optArg.equals("-t", "--threads")) {
				_config.threads = util::parseUInt32(optArg.arg);
                optThreads = true;
            } else if(optArg.equals("-b", "--blocks")) {
                _config.blocks = util::parseUInt32(optArg.arg);
                optBlocks = true;
			} else if(optArg.equals("-p", "--points")) {
				_config.pointsPerThread = util::parseUInt32(optArg.arg);
                optPoints = true;
			} else if(optArg.equals("-d", "--device")) {
				_config.device = util::parseUInt32(optArg.arg);
				_optDevice = true;
			} else if(optArg.equals("-c", "--compressed")) {
				optCompressed = true;
            } else if(optArg.equals("-u", "--uncompressed")) {
                optUncompressed = true;
            } else if(optArg.equals("", "--compression")) {
                _config.compression = parseCompressionString(optArg.arg);
			} else if(optArg.equals("-i", "--in")) {
				_config.targetsFile = optArg.arg;
			} else if(optArg.equals("-o", "--out")) {
				_config.resultsFile = optArg.arg;
            } else if(optArg.equals("", "--list-devices")) {
                listDevices = true;
            } else if(optArg.equals("", "--continue")) {
                _config.checkpointFile = optArg.arg;
            } else if(optArg.equals("", "--keyspace")) {
                secp256k1::uint256 start;
                secp256k1::uint256 end;

                parseKeyspace(optArg.arg, start, end);

                if(start.cmp(secp256k1::N) > 0) {
                    throw std::string("argument is out of range");
                }
                if(start.isZero()) {
                    throw std::string("argument is out of range");
                }

                if(end.cmp(secp256k1::N) > 0) {
                    throw std::string("argument is out of range");
                }

                if(start.cmp(end) > 0) {
                    throw std::string("Invalid argument");
                }

                _config.startKey = start;
                _config.nextKey = start;
                _config.endKey = end;
            } else if(optArg.equals("", "--share")) {
                if(!parseShare(optArg.arg, shareIdx, numShares)) {
                    throw std::string("Invalid argument");
                }
                optShares = true;
            } else if(optArg.equals("", "--stride")) {
                try {
                    _config.stride = secp256k1::uint256(optArg.arg);
                } catch(...) {
                    throw std::string("invalid argument: : expected hex string");
                }

                if(_config.stride.cmp(secp256k1::N) >= 0) {
                    throw std::string("argument is out of range");
                }

                if(_config.stride.cmp(0) == 0) {
                    throw std::string("argument is out of range");
                }
            } else if(optArg.equals("-f", "--follow")) {
                _config.follow = true;
            }

		} catch(std::string err) {
			Logger::log(LogLevel::Error, "Error " + opt + ": " + err);
			return 1;
		}
	}

    if(listDevices) {
        printDeviceList(_devices);
        return 0;
    }

	if(_optDevice && (_config.device < 0 || _config.device >= (int)_devices.size())) {
		Logger::log(LogLevel::Error, "device " + util::format(_config.device) + " does not exist");
		return 1;
	}

	// Parse operands
	std::vector<std::string> ops = parser.getOperands();

    // If there are no operands, then we must be reading from a file, otherwise
    // expect addresses on the commandline
	if(ops.size() == 0) {
		if(_config.targetsFile.length() == 0) {
			Logger::log(LogLevel::Error, "Missing arguments");
			usage();
			return 1;
		}
	} else {
		for(unsigned int i = 0; i < ops.size(); i++) {
            if(!Address::verifyAddress(ops[i])) {
                Logger::log(LogLevel::Error, "Invalid address '" + ops[i] + "'");
                return 1;
            }
			_config.targets.push_back(ops[i]);
		}
	}
    
    // Calculate where to start and end in the keyspace when the --share option is used
    if(optShares) {
        Logger::log(LogLevel::Info, "Share " + util::format(shareIdx) + " of " + util::format(numShares));
        secp256k1::uint256 numKeys = _config.endKey - _config.nextKey + 1;

        secp256k1::uint256 diff = numKeys.mod(numShares);
        numKeys = numKeys - diff;

        secp256k1::uint256 shareSize = numKeys.div(numShares);

        secp256k1::uint256 startPos = _config.nextKey + (shareSize * (shareIdx - 1));

        if(shareIdx < numShares) {
            secp256k1::uint256 endPos = _config.nextKey + (shareSize * (shareIdx)) - 1;
            _config.endKey = endPos;
        }

        _config.nextKey = startPos;
        _config.startKey = startPos;
    }

	// Check option for compressed, uncompressed, or both
	if(optCompressed && optUncompressed) {
		_config.compression = PointCompressionType::BOTH;
	} else if(optCompressed) {
		_config.compression = PointCompressionType::COMPRESSED;
	} else if(optUncompressed) {
		_config.compression = PointCompressionType::UNCOMPRESSED;
	}

    if(_config.checkpointFile.length() > 0) {
        try {
            readCheckpointFile();
        } catch(std::string &err) {
            Logger::log(LogLevel::Error, err);
            return 1;
        }
    }

    return run();
}