#include "cudabridge.h"

#include <climits>

#include "Logger.h"
#include "util.h"


__global__ void keyFinderKernel(int points, int compression);
__global__ void keyFinderKernelWithDouble(int points, int compression);

void callKeyFinderKernel(int blocks, int threads, int points, bool useDouble, int compression)
{
	if(useDouble) {
		keyFinderKernelWithDouble <<<blocks, threads >>>(points, compression);
	} else {
		keyFinderKernel <<<blocks, threads>>> (points, compression);
	}
	waitForKernel();
}


void waitForKernel()
{
    // Check for kernel launch error
    cudaError_t err = cudaGetLastError();

    if(err != cudaSuccess) {
        throw cuda::CudaException(err);
    }
 
    // Wait for kernel to complete
    err = cudaDeviceSynchronize();
	fflush(stdout);
	if(err != cudaSuccess) {
		throw cuda::CudaException(err);
	}
}

// X, Y, and the search chain. The private-key buffer used while building
// starting points is freed before the search chain is allocated.
static const uint64_t BYTES_PER_POINT = 96;

// One wave occupies every SM. A few extra waves keep the device busy between
// launches without allocating a starting point for every free byte of HBM
// (that vector is also built in host memory, once per device, at the same time).
static const int MAX_WAVES = 8;

template <typename Kernel>
static bool queryKernel(Kernel kernel, int threads, int &numRegs, int &blocksPerSm, std::string &err)
{
	cudaFuncAttributes attr;
	cudaError_t status = cudaFuncGetAttributes(&attr, kernel);
	if(status != cudaSuccess) {
		err = cudaGetErrorString(status);
		return false;
	}

	numRegs = attr.numRegs;
	blocksPerSm = 0;

	status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSm, kernel, threads, (size_t)0);
	if(status != cudaSuccess) {
		cudaGetLastError();
		blocksPerSm = 0;
	}

	return true;
}

static uint64_t gridPointCount(int blocks, int threads, int points)
{
	return (uint64_t)blocks * (uint64_t)threads * (uint64_t)points;
}

static void shrinkToFit(int &blocks, int threads, int &points, uint64_t maxPoints)
{
	while(points > 1 && gridPointCount(blocks, threads, points) > maxPoints) {
		points /= 2;
	}

	while(blocks > 1 && gridPointCount(blocks, threads, points) > maxPoints) {
		blocks /= 2;
	}

	if(gridPointCount(blocks, threads, points) <= maxPoints) {
		return;
	}

	uint64_t denom = (uint64_t)threads * (uint64_t)points;
	if(denom == 0) {
		points = 1;
		denom = (uint64_t)threads;
	}

	uint64_t fitBlocks = maxPoints / denom;
	if(fitBlocks < 1) {
		points = 1;
		fitBlocks = maxPoints / (uint64_t)threads;
	}
	if(fitBlocks < 1) {
		fitBlocks = 1;
	}
	if(fitBlocks > (uint64_t)INT_MAX) {
		fitBlocks = (uint64_t)INT_MAX;
	}

	blocks = (int)fitBlocks;
}

bool fitLaunchConfig(int deviceId, int &blocks, int &threads, int &points, std::string &err)
{
	cudaError_t status = cudaSetDevice(deviceId);
	if(status != cudaSuccess) {
		err = cudaGetErrorString(status);
		return false;
	}

	// Must run before any call that creates a context on this device.
	status = cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
	if(status == cudaErrorSetOnActiveProcess) {
		cudaGetLastError();
	} else if(status != cudaSuccess) {
		err = cudaGetErrorString(status);
		return false;
	}

	cudaDeviceProp prop;
	status = cudaGetDeviceProperties(&prop, deviceId);
	if(status != cudaSuccess) {
		err = cudaGetErrorString(status);
		return false;
	}

	int requestedBlocks = blocks;
	int requestedThreads = threads;
	int requestedPoints = points;

	int threadCandidate = requestedThreads == 0 ? 256 : requestedThreads;
	if(threadCandidate > 256) {
		threadCandidate = 256;
	}
	if(threadCandidate > prop.maxThreadsPerBlock) {
		threadCandidate = prop.maxThreadsPerBlock;
	}
	threadCandidate = (threadCandidate / 32) * 32;
	if(threadCandidate < 32) {
		err = "threads per block must be at least 32";
		return false;
	}

	int chosenThreads = 0;
	int blocksPerSm = 0;

	int t = threadCandidate;
	while(t >= 32) {
		int regsKey = 0;
		int regsDouble = 0;
		int regsInit = 0;
		int blocksKey = 0;
		int blocksDouble = 0;
		int blocksInit = 0;

		if(!queryKernel(keyFinderKernel, t, regsKey, blocksKey, err)) {
			return false;
		}
		if(!queryKernel(keyFinderKernelWithDouble, t, regsDouble, blocksDouble, err)) {
			return false;
		}

		status = queryMultiplyStepLaunch(t, regsInit, blocksInit);
		if(status != cudaSuccess) {
			err = cudaGetErrorString(status);
			return false;
		}

		int regs = regsKey;
		if(regsDouble > regs) {
			regs = regsDouble;
		}
		if(regsInit > regs) {
			regs = regsInit;
		}

		if(regs > 0 && prop.regsPerMultiprocessor > 0) {
			int maxByRegs = (prop.regsPerMultiprocessor / regs / 32) * 32;
			if(t > maxByRegs) {
				t = maxByRegs;
				if(t < 32) {
					break;
				}
				continue;
			}
		}

		int resident = blocksKey;
		if(blocksDouble < resident) {
			resident = blocksDouble;
		}
		if(blocksInit < resident) {
			resident = blocksInit;
		}

		if(resident > 0) {
			chosenThreads = t;
			blocksPerSm = resident;
			break;
		}

		t = (t / 2 / 32) * 32;
	}

	if(chosenThreads == 0 || blocksPerSm <= 0) {
		err = "kernel asks for more registers or shared memory than this device can launch";
		return false;
	}

	int pointCandidate = requestedPoints == 0 ? 128 : requestedPoints;
	if(pointCandidate < 1) {
		pointCandidate = 1;
	}

	size_t freeMem = 0;
	size_t totalMem = 0;
	status = cudaMemGetInfo(&freeMem, &totalMem);
	if(status != cudaSuccess) {
		err = cudaGetErrorString(status);
		return false;
	}

	uint64_t budget = (uint64_t)freeMem / 2;
	if(budget < BYTES_PER_POINT) {
		budget = BYTES_PER_POINT;
	}

	uint64_t maxPoints = budget / BYTES_PER_POINT;
	if(maxPoints > (uint64_t)INT_MAX) {
		maxPoints = (uint64_t)INT_MAX;
	}
	if(maxPoints < 1) {
		maxPoints = 1;
	}

	uint64_t minBlocks64 = (uint64_t)blocksPerSm * (uint64_t)prop.multiProcessorCount;
	if(minBlocks64 < 1) {
		minBlocks64 = 1;
	}
	if(minBlocks64 > (uint64_t)INT_MAX) {
		minBlocks64 = (uint64_t)INT_MAX;
	}
	int minBlocks = (int)minBlocks64;

	int chosenBlocks = minBlocks;
	if(requestedBlocks > 0) {
		chosenBlocks = requestedBlocks;
	} else {
		for(int wave = 1; wave <= MAX_WAVES; wave++) {
			uint64_t candidate64 = (uint64_t)wave * (uint64_t)minBlocks;
			if(candidate64 > (uint64_t)INT_MAX) {
				break;
			}
			int candidate = (int)candidate64;
			if(gridPointCount(candidate, chosenThreads, pointCandidate) <= maxPoints) {
				chosenBlocks = candidate;
			} else {
				break;
			}
		}
	}

	shrinkToFit(chosenBlocks, chosenThreads, pointCandidate, maxPoints);

	if(chosenBlocks < 1 || chosenThreads < 32 || pointCandidate < 1) {
		err = "not enough GPU memory to launch";
		return false;
	}

	if(gridPointCount(chosenBlocks, chosenThreads, pointCandidate) > (uint64_t)INT_MAX) {
		err = "grid is too large for 32-bit point indexes";
		return false;
	}

	bool clamped = false;
	if(requestedBlocks > 0 && requestedBlocks != chosenBlocks) {
		clamped = true;
	}
	if(requestedThreads > 0 && requestedThreads != chosenThreads) {
		clamped = true;
	}
	if(requestedPoints > 0 && requestedPoints != pointCandidate) {
		clamped = true;
	}

	std::string msg = std::string(prop.name) + " (GPU " + util::format(deviceId) + ") launch: "
		+ util::format(chosenBlocks) + " blocks, "
		+ util::format(chosenThreads) + " threads, "
		+ util::format(pointCandidate) + " points";
	if(clamped) {
		msg += " (clamped to fit device limits)";
	}
	Logger::log(LogLevel::Info, msg);

	blocks = chosenBlocks;
	threads = chosenThreads;
	points = pointCandidate;
	return true;
}