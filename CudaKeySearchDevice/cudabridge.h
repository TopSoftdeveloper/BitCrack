#ifndef _BRIDGE_H
#define _BRIDGE_H

#include<cuda.h>
#include<cuda_runtime.h>
#include<string>
#include "cudaUtil.h"
#include "secp256k1.h"


void callKeyFinderKernel(int blocks, int threads, int points, bool useDouble, int compression);

void waitForKernel();

cudaError_t setIncrementorPoint(const secp256k1::uint256 &x, const secp256k1::uint256 &y);
cudaError_t allocateChainBuf(unsigned int count);
void cleanupChainBuf();

// Registers and resident blocks for the starting-point kernel. Defined next to that kernel.
cudaError_t queryMultiplyStepLaunch(int threads, int &numRegs, int &blocksPerSm);

// 0 for blocks, threads, or points means "choose a value that fills this device".
// Non-zero values are kept when they fit, and reduced when they would fail to launch
// or would allocate more than half of the free device memory. Returns false and sets
// err when no launch fits.
bool fitLaunchConfig(int deviceId, int &blocks, int &threads, int &points, std::string &err);

#endif