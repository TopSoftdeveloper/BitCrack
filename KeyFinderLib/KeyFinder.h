#ifndef _KEY_FINDER_H
#define _KEY_FINDER_H

#include <stdint.h>
#include <atomic>
#include <vector>
#include <set>
#include "secp256k1.h"
#include "KeySearchTypes.h"
#include "KeySearchDevice.h"


class KeyFinder {

private:

    KeySearchDevice *_device;

	unsigned int _compression;

	std::set<KeySearchTarget> _targets;

	uint64_t _statusInterval;

    secp256k1::uint256 _stride = 1;
	uint64_t _iterCount;
	uint64_t _total;
	uint64_t _totalTime;

    secp256k1::uint256 _startKey;
    secp256k1::uint256 _endKey;

	// Each index of each thread gets a flag to indicate if it found a valid hash.
	// stop() is called from other device threads, so both flags are atomic.
	// _stopRequested stays set so a stop that arrives before run() is not lost.
	std::atomic<bool> _running;
	std::atomic<bool> _stopRequested;
	std::atomic<bool> _helpWanted;

	void(*_resultCallback)(KeySearchResult);
	void(*_statusCallback)(KeySearchStatus);


	static void defaultResultCallback(KeySearchResult result);
	static void defaultStatusCallback(KeySearchStatus status);

	void removeTargetFromList(const unsigned int value[5]);
	bool isTargetInList(const unsigned int value[5]);
	void setTargetsOnDevice();

public:

    KeyFinder(const secp256k1::uint256 &startKey, const secp256k1::uint256 &endKey, int compression, KeySearchDevice* device, const secp256k1::uint256 &stride);

	~KeyFinder();

	void init();
	void run();
	void stop();
	// Ask run() to report status on the next step so idle GPUs can share its range.
	void requestHelp();

	void setResultCallback(void(*callback)(KeySearchResult));
	void setStatusCallback(void(*callback)(KeySearchStatus));
	void setStatusInterval(uint64_t interval);

	void setTargets(std::string targetFile);
	void setTargets(std::vector<std::string> &targets);

    secp256k1::uint256 getNextKey();
};

#endif