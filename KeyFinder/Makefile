CPPSRC:=$(wildcard *.cpp) ../progresscrypt/ProgressCrypt.cpp ../foundcrypt/FoundCrypt.cpp

all:
ifeq ($(BUILD_CUDA), 1)
	${CXX} -x c -std=c99 -O3 -c -o monocypher.o ../foundcrypt/monocypher.c
	${CXX} -DBUILD_CUDA -o cuKeyFinder.bin ${CPPSRC} monocypher.o ${INCLUDE} -I../progresscrypt -I../foundcrypt -I${CUDA_INCLUDE} ${CXXFLAGS} ${LIBS} -L${CUDA_LIB} -lkeyfinder -laddressutil -lsecp256k1 -lcryptoutil -lsecp256k1 -lcudautil -llogger -lutil -lCudaKeySearchDevice -lcudadevrt -lcudart -lcmdparse -pthread
	mkdir -p $(BINDIR)
	cp cuKeyFinder.bin $(BINDIR)/cuBitCrack
endif
ifeq ($(BUILD_OPENCL),1)
	${CXX} -x c -std=c99 -O3 -c -o monocypher.o ../foundcrypt/monocypher.c
	${CXX} -DBUILD_OPENCL -o clKeyFinder.bin ${CPPSRC} monocypher.o ${INCLUDE} -I../progresscrypt -I../foundcrypt -I${OPENCL_INCLUDE} ${CXXFLAGS} ${LIBS} -L${OPENCL_LIB} -lkeyfinder -laddressutil -lsecp256k1 -lcryptoutil -lsecp256k1 -lCLKeySearchDevice -lclutil -lOpenCL -llogger -lutil -lcmdparse -pthread
	mkdir -p $(BINDIR)
	cp clKeyFinder.bin $(BINDIR)/clBitCrack
endif

clean:
	rm -rf cuKeyFinder.bin
	rm -rf clKeyFinder.bin
	rm -rf monocypher.o
