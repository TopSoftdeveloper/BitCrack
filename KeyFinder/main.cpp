#include <stdio.h>
#include <fstream>
#include <iostream>
#include <thread>
#include <mutex>
#include <map>
#include <exception>

#include "KeyFinder.h"
#include "AddressUtil.h"
#include "util.h"
#include "secp256k1.h"
#include "CmdParse.h"
#include "Logger.h"
#include "ConfigFile.h"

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

struct DeviceJob {
    DeviceManager::DeviceInfo info;
    secp256k1::uint256 startKey;
    secp256k1::uint256 endKey;
    secp256k1::uint256 nextKey;
    bool empty;
    double speed;
    uint64_t keysThisRun;
    uint64_t freeMemory;
    uint64_t deviceMemory;
    uint64_t targets;
    std::string error;

    DeviceJob()
        : empty(true), speed(0), keysThisRun(0), freeMemory(0), deviceMemory(0), targets(0)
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
static std::vector<DeviceJob> _jobs;
static std::vector<KeyFinder *> _finders;
static thread_local int _jobIndex = -1;
static bool _optDevice = false;
static std::map<int, secp256k1::uint256> _checkpointNext;
static bool _checkpointHasDevices = false;

void writeCheckpointUnlocked(bool force);

static uint64_t _lastUpdate = 0;
static uint64_t _runningTime = 0;
static uint64_t _startTime = 0;

/**
* Callback to display the private key
*/
void resultCallback(KeySearchResult info)
{
	std::lock_guard<std::mutex> lock(_stateMutex);

	// Report 2*key+1 instead of the raw private key.
	secp256k1::uint256 reportedKey = info.privateKey.mul(2).add(1);

	if(_config.resultsFile.length() != 0) {
		Logger::log(LogLevel::Info, "Found key for address '" + info.address + "'. Written to '" + _config.resultsFile + "'");

		std::string s = info.address + " " + reportedKey.toString(16) + " " + info.publicKey.toString(info.compressed);
		util::appendToFile(_config.resultsFile, s);
	} else {
		std::string logStr = "Address:     " + info.address + "\n";
		logStr += "Private key: " + reportedKey.toString(16) + "\n";
		logStr += "Compressed:  ";

		if(info.compressed) {
			logStr += "yes\n";
		} else {
			logStr += "no\n";
		}

		logStr += "Public key:  \n";

		if(info.compressed) {
			logStr += info.publicKey.toString(true) + "\n";
		} else {
			logStr += info.publicKey.x.toString(16) + "\n";
			logStr += info.publicKey.y.toString(16) + "\n";
		}

		Logger::log(LogLevel::Info, logStr);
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
        printf("Memory: %lldMB\n", devices[i].memory / ((uint64_t)1024 * 1024));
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

void writeCheckpointUnlocked(bool force)
{
    if(_config.checkpointFile.length() == 0) {
        return;
    }

    uint64_t t = util::getSystemTime();
    bool due = (t - _lastUpdate) >= _config.checkpointInterval;
    if(!force && !due) {
        return;
    }

    secp256k1::uint256 minNext = _config.endKey;
    bool haveNext = false;
    for(size_t i = 0; i < _jobs.size(); i++) {
        if(_jobs[i].empty) {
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

    std::ofstream tmp(_config.checkpointFile, std::ios::out);

    tmp << "start=" << _config.startKey.toString() << std::endl;
    tmp << "next=" << minNext.toString() << std::endl;
    tmp << "end=" << _config.endKey.toString() << std::endl;
    tmp << "blocks=" << _config.blocks << std::endl;
    tmp << "threads=" << _config.threads << std::endl;
    tmp << "points=" << _config.pointsPerThread << std::endl;
    tmp << "compression=" << getCompressionString(_config.compression) << std::endl;
    if(_optDevice) {
        tmp << "device=" << _config.device << std::endl;
    } else {
        tmp << "device=all" << std::endl;
    }
    tmp << "elapsed=" << (_config.elapsed + util::getSystemTime() - _startTime) << std::endl;
    tmp << "stride=" << _config.stride.toString() << std::endl;

    for(size_t i = 0; i < _jobs.size(); i++) {
        tmp << "next." << _jobs[i].info.id << "=" << _jobs[i].nextKey.toString() << std::endl;
    }

    tmp.close();

    if(due) {
        Logger::log(LogLevel::Info, "Checkpoint");
    }
    _lastUpdate = t;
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

    _config.startKey = secp256k1::uint256(entries["start"].value);
    _config.nextKey = secp256k1::uint256(entries["next"].value);
    _config.endKey = secp256k1::uint256(entries["end"].value);

    if(_config.threads == 0 && entries.find("threads") != entries.end()) {
        _config.threads = util::parseUInt32(entries["threads"].value);
    }
    if(_config.blocks == 0 && entries.find("blocks") != entries.end()) {
        _config.blocks = util::parseUInt32(entries["blocks"].value);
    }
    if(_config.pointsPerThread == 0 && entries.find("points") != entries.end()) {
        _config.pointsPerThread = util::parseUInt32(entries["points"].value);
    }
    if(entries.find("compression") != entries.end()) {
        _config.compression = parseCompressionString(entries["compression"].value);
    }
    if(entries.find("elapsed") != entries.end()) {
        _config.elapsed = util::parseUInt32(entries["elapsed"].value);
    }
    if(entries.find("stride") != entries.end()) {
        _config.stride = util::parseUInt64(entries["stride"].value);
    }

    _checkpointNext.clear();
    _checkpointHasDevices = false;
    for(std::map<std::string, ConfigFileEntry>::iterator it = entries.begin(); it != entries.end(); ++it) {
        const std::string &key = it->first;
        if(key.size() > 5 && key.compare(0, 5, "next.") == 0) {
            try {
                int id = (int)util::parseUInt32(key.substr(5));
                _checkpointNext[id] = secp256k1::uint256(it->second.value);
                _checkpointHasDevices = true;
            } catch(...) {
            }
        }
    }

    _config.totalkeys = (_config.nextKey - _config.startKey).toUint64();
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

struct FinderRegistration {
    int index;
    KeyFinder *finder;

    FinderRegistration(int idx, KeyFinder *f) : index(idx), finder(f)
    {
        std::lock_guard<std::mutex> lock(_stateMutex);
        _finders[index] = finder;
    }

    ~FinderRegistration()
    {
        std::lock_guard<std::mutex> lock(_stateMutex);
        if(index >= 0 && index < (int)_finders.size() && _finders[index] == finder) {
            _finders[index] = NULL;
        }
    }
};

static void runDevice(int index)
{
    _jobIndex = index;
    KeySearchDevice *device = NULL;

    try {
        DeviceJob &job = _jobs[index];
        if(job.empty || job.nextKey.cmp(job.endKey) > 0) {
            Logger::log(LogLevel::Info, "GPU " + util::format(job.info.id) + " has no keys left in its range");
            std::lock_guard<std::mutex> lock(_stateMutex);
            job.empty = true;
            return;
        }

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

        Logger::log(LogLevel::Info, "GPU " + util::format(job.info.id) + " " + job.info.name
            + " " + job.nextKey.toString() + " : " + job.endKey.toString());

        device = getDeviceContext(job.info, blocks, threads, points);
        if(device == NULL) {
            throw KeySearchException("No implementation for this device");
        }

        KeyFinder finder(job.nextKey, job.endKey, _config.compression, device, _config.stride);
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

        {
            std::lock_guard<std::mutex> lock(_stateMutex);
            job.nextKey = finder.getNextKey();
            writeCheckpointUnlocked(true);
        }
    } catch(KeySearchException &ex) {
        std::lock_guard<std::mutex> lock(_stateMutex);
        _jobs[index].error = ex.msg;
        Logger::log(LogLevel::Error, "GPU " + util::format(_jobs[index].info.id) + ": " + ex.msg);
    } catch(std::string &err) {
        std::lock_guard<std::mutex> lock(_stateMutex);
        _jobs[index].error = err;
        Logger::log(LogLevel::Error, "GPU " + util::format(_jobs[index].info.id) + ": " + err);
    } catch(const std::exception &ex) {
        std::lock_guard<std::mutex> lock(_stateMutex);
        _jobs[index].error = ex.what();
        Logger::log(LogLevel::Error, "GPU " + util::format(_jobs[index].info.id) + ": " + ex.what());
    } catch(...) {
        std::lock_guard<std::mutex> lock(_stateMutex);
        _jobs[index].error = "unknown error";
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

        bool restore = _checkpointHasDevices;
        if(restore && _checkpointNext.size() != selected.size()) {
            restore = false;
        }
        if(restore) {
            for(size_t i = 0; i < selected.size(); i++) {
                if(_checkpointNext.find(selected[i].id) == _checkpointNext.end()) {
                    restore = false;
                    break;
                }
            }
        }

        std::vector<KeyspaceShare> shares;
        if(restore) {
            splitRange(_config.startKey, _config.endKey, (int)selected.size(), shares);
        } else {
            splitRange(_config.nextKey, _config.endKey, (int)selected.size(), shares);
        }

        _jobs.clear();
        _jobs.resize(selected.size());
        _finders.assign(selected.size(), (KeyFinder *)NULL);

        uint64_t alreadyDone = 0;
        for(size_t i = 0; i < selected.size(); i++) {
            DeviceJob &job = _jobs[i];
            job.info = selected[i];
            job.startKey = shares[i].start;
            job.endKey = shares[i].end;
            job.nextKey = shares[i].start;
            job.empty = shares[i].empty;
            job.speed = 0;
            job.keysThisRun = 0;
            job.freeMemory = job.info.memory;
            job.deviceMemory = job.info.memory;
            job.targets = 0;
            job.error.clear();

            if(restore) {
                std::map<int, secp256k1::uint256>::iterator it = _checkpointNext.find(job.info.id);
                if(it != _checkpointNext.end() && !job.empty) {
                    if(it->second.cmp(job.endKey) > 0) {
                        job.nextKey = it->second;
                        job.empty = true;
                    } else if(it->second.cmp(job.startKey) > 0) {
                        job.nextKey = it->second;
                    }
                }
            }

            if(!job.empty && job.nextKey.cmp(job.startKey) > 0) {
                alreadyDone += job.nextKey.sub(job.startKey).toUint64();
            }
        }

        if(restore) {
            _config.totalkeys = alreadyDone;
        }

        Logger::log(LogLevel::Info, "Compression: " + getCompressionString(_config.compression));
        Logger::log(LogLevel::Info, "Starting at: " + _config.nextKey.toString());
        Logger::log(LogLevel::Info, "Ending at:   " + _config.endKey.toString());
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
        readCheckpointFile();
    }

    return run();
}