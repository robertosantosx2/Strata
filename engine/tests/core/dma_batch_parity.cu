// Byte parity and event ordering for independent pinned-host expert uploads.
#include "strata/core/dma_batch.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif
#define CK(call) do { auto e=(call); if(e!=cudaSuccess) { \
    std::fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(e)); return 1; } } while(0)
int main(int argc, char** argv) {
    int device_count = 0;
    const cudaError_t device_status = cudaGetDeviceCount(&device_count);
    if (device_status != cudaSuccess || device_count == 0) {
        std::fprintf(stderr, "SKIP: CUDA DMA parity requires an available CUDA device (%s)\n",
                     cudaGetErrorString(device_status));
        (void) cudaGetLastError();
        return 77;
    }
    const bool registered = argc > 1 && !std::strcmp(argv[1], "--registered");
    int runtime=0, driver=0;
    CK(cudaRuntimeGetVersion(&runtime)); CK(cudaDriverGetVersion(&driver));
    std::printf("headers=%d runtime=%d driver=%d registered=%d\n", CUDART_VERSION, runtime, driver, registered);
    constexpr size_t capacity=129u*2u*1024u*1024u;
    uint8_t *host=nullptr,*out=nullptr,*device=nullptr;
#if defined(_WIN32)
    if (registered) {
        host=(uint8_t*)VirtualAlloc(nullptr,capacity,MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE);
        if (!host) return 3;
        CK(cudaHostRegister(host,capacity,cudaHostRegisterPortable));
    } else
#endif
    CK(cudaMallocHost(&host,capacity));
    CK(cudaMallocHost(&out,capacity));
    CK(cudaMalloc(&device,capacity));
    for(size_t i=0;i<capacity;++i) host[i]=(uint8_t)((i*17+(i>>8)*31+(i>>17))&255);
    cudaStream_t copy,consume; cudaEvent_t ready;
    CK(cudaStreamCreateWithFlags(&copy,cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&consume,cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
    int cases=0;
    for(size_t bytes:{size_t(37),size_t(4096),size_t(2*1024*1024)}) {
        for(int n:{0,1,4,17,64,128,129}) for(int mode:{0,1,2}) {
            std::vector<const uint8_t*> src(n);
            for(int i=0;i<n;++i) src[i]=host+(size_t)((i*37)%129)*bytes;
            std::printf("case mode=%d n=%d bytes=%zu\n",mode,n,bytes); std::fflush(stdout);
            CK(cudaMemsetAsync(device,0xa5,std::max<size_t>(bytes*n,1),copy));
            CK(strata::core::copy_expert_blobs(device,src.data(),n,bytes,copy,mode));
            CK(cudaEventRecord(ready,copy));
            CK(cudaStreamWaitEvent(consume,ready,0));
            CK(cudaMemcpyAsync(out,device,std::max<size_t>(bytes*n,1),cudaMemcpyDeviceToHost,consume));
            CK(cudaStreamSynchronize(consume));
            if(!n && out[0]!=0xa5) return 2;
            for(int i=0;i<n;++i) if(std::memcmp(out+(size_t)i*bytes,src[i],bytes)) {
                std::fprintf(stderr,"mismatch mode=%d n=%d bytes=%zu i=%d\n",mode,n,bytes,i);return 2;
            }
            ++cases;
        }
    }
    std::printf("PASS: %d byte-parity/event-order cases, CUDA %d\n",cases,CUDART_VERSION);
    // Direct dst2 and mixed dst2/staging byte-parity cases (reuses disjoint upper half of device buffer).
    int dst2_cases=0;
    const size_t direct_off=capacity/2;
    for(size_t bytes:{size_t(37),size_t(4096)}) {
        for(int n:{1,4,17}) for(int mode:{0,1,2}) for(int pattern:{0,1}) {
            // pattern 0 = all direct dst2, pattern 1 = mixed (even -> direct dst2, odd -> staging)
            std::vector<const uint8_t*> src(n);
            std::vector<unsigned long long> dst2(n, 0ULL);
            for(int i=0;i<n;++i) {
                src[i]=host+(size_t)((i*37)%129)*bytes;
                if (pattern == 0 || (i % 2) == 0)
                    dst2[i]=(unsigned long long)(uintptr_t)(device+direct_off+(size_t)i*bytes);
            }
            const size_t span=(size_t)n*bytes;
            CK(cudaMemsetAsync(device,0xa5,span,copy));
            CK(cudaMemsetAsync(device+direct_off,0x5a,span,copy));
            CK(strata::core::copy_expert_blobs(device,src.data(),n,bytes,copy,mode,dst2.data()));
            CK(cudaEventRecord(ready,copy));
            CK(cudaStreamWaitEvent(consume,ready,0));
            CK(cudaMemcpyAsync(out,device,span,cudaMemcpyDeviceToHost,consume));
            CK(cudaMemcpyAsync(out+direct_off,device+direct_off,span,cudaMemcpyDeviceToHost,consume));
            CK(cudaStreamSynchronize(consume));
            for(int i=0;i<n;++i) {
                const bool is_direct=(dst2[i]!=0ULL);
                const uint8_t* got=is_direct ? (out+direct_off+(size_t)i*bytes) : (out+(size_t)i*bytes);
                if(std::memcmp(got,src[i],bytes)) {
                    std::fprintf(stderr,"dst2 mismatch pattern=%d mode=%d n=%d bytes=%zu i=%d\n",pattern,mode,n,bytes,i);
                    return 2;
                }
                const uint8_t* untouched=is_direct ? (out+(size_t)i*bytes) : (out+direct_off+(size_t)i*bytes);
                const uint8_t sentinel=is_direct ? 0xa5 : 0x5a;
                for(size_t b=0;b<bytes;++b) if(untouched[b]!=sentinel) {
                    std::fprintf(stderr,"dst2 clobber pattern=%d mode=%d n=%d bytes=%zu i=%d\n",pattern,mode,n,bytes,i);
                    return 2;
                }
            }
            ++dst2_cases;
        }
    }
    std::printf("PASS: %d direct/mixed dst2 byte-parity cases\n",dst2_cases);
    // Segmented expert parts: independent GGUF gate/up/down mappings, staging and direct dst2 slots.
    {
        constexpr size_t blob_bytes = 1024;
        constexpr int n = 64; // 192 parts exercises the two-batch CUDA submission boundary
        const size_t span = (size_t)n * blob_bytes;
        std::vector<std::array<strata::core::ExpertDmaPart, 3>> storage(n);
        std::vector<const strata::core::ExpertDmaPart*> parts(n);
        std::vector<int> counts(n, 3);
        std::vector<unsigned long long> direct_slots(n, 0ULL);
        const size_t part_bytes[3] = {128, 256, 64};
        const size_t part_offsets[3] = {0, 256, 768};
        for (int i = 0; i < n; ++i) {
            parts[i] = storage[i].data();
            for (int j = 0; j < 3; ++j) {
                const uint8_t* src_part = host + (size_t)(i * 3 + j) * 4096;
                storage[i][j] = {src_part, part_bytes[j], part_offsets[j]};
            }
        }
        for (int pattern = 0; pattern < 3; ++pattern) { // 0 staging, 1 direct, 2 mixed
            std::fill(direct_slots.begin(), direct_slots.end(), 0ULL);
            for (int i = 0; i < n; ++i)
                if (pattern == 1 || (pattern == 2 && (i & 1) == 0))
                    direct_slots[i] = (unsigned long long)(uintptr_t)(device + direct_off + (size_t)i * blob_bytes);
            CK(cudaMemsetAsync(device, 0xa5, span, copy));
            CK(cudaMemsetAsync(device + direct_off, 0x5a, span, copy));
            CK(strata::core::copy_expert_parts(device, parts.data(), counts.data(), n, blob_bytes,
                                                copy, 1, direct_slots.data()));
            CK(cudaEventRecord(ready, copy));
            CK(cudaStreamWaitEvent(consume, ready, 0));
            CK(cudaMemcpyAsync(out, device, span, cudaMemcpyDeviceToHost, consume));
            CK(cudaMemcpyAsync(out + direct_off, device + direct_off, span, cudaMemcpyDeviceToHost, consume));
            CK(cudaStreamSynchronize(consume));
            for (int i = 0; i < n; ++i) {
                const bool direct = direct_slots[i] != 0ULL;
                const uint8_t* got = direct ? out + direct_off + (size_t)i * blob_bytes
                                            : out + (size_t)i * blob_bytes;
                const uint8_t sentinel = direct ? 0x5a : 0xa5;
                for (int j = 0; j < 3; ++j) {
                    if (std::memcmp(got + part_offsets[j], storage[i][j].src, part_bytes[j]) != 0) {
                        std::fprintf(stderr, "segmented part mismatch pattern=%d expert=%d part=%d\n", pattern, i, j);
                        return 2;
                    }
                }
                // Gaps remain untouched, proving that each part lands at its declared logical offset.
                for (size_t b = 128; b < 256; ++b) if (got[b] != sentinel) return 2;
                for (size_t b = 512; b < 768; ++b) if (got[b] != sentinel) return 2;
            }
        }
        // A malformed final part must reject the entire submission before any earlier part is enqueued.
        std::fill(direct_slots.begin(), direct_slots.end(), 0ULL);
        CK(cudaMemsetAsync(device, 0xa5, span, copy));
        CK(cudaStreamSynchronize(copy));
        const uint64_t saved_offset = storage[n - 1][2].dst_offset;
        storage[n - 1][2].dst_offset = blob_bytes;
        if (strata::core::copy_expert_parts(device, parts.data(), counts.data(), n, blob_bytes,
                                             copy, 0, direct_slots.data()) == cudaSuccess) {
            std::fprintf(stderr, "expected invalid segmented destination range rejection\n");
            return 2;
        }
        (void)cudaGetLastError();
        CK(cudaMemcpyAsync(out, device, span, cudaMemcpyDeviceToHost, copy));
        CK(cudaStreamSynchronize(copy));
        for (size_t b = 0; b < span; ++b)
            if (out[b] != 0xa5) { std::fprintf(stderr, "invalid submission enqueued part copies\n"); return 2; }
        storage[n - 1][2].dst_offset = saved_offset;

        // Overlapping logical role ranges are malformed too; reject before any copy is queued.
        CK(cudaMemsetAsync(device, 0x3c, span, copy));
        CK(cudaStreamSynchronize(copy));
        const uint64_t saved_overlap_offset = storage[n - 1][2].dst_offset;
        storage[n - 1][2].dst_offset = 100; // overlaps gate [0,128)
        if (strata::core::copy_expert_parts(device, parts.data(), counts.data(), n, blob_bytes,
                                             copy, 0, direct_slots.data()) == cudaSuccess) {
            std::fprintf(stderr, "expected overlapping segmented destination rejection\\n");
            return 2;
        }
        (void)cudaGetLastError();
        CK(cudaMemcpyAsync(out, device, span, cudaMemcpyDeviceToHost, copy));
        CK(cudaStreamSynchronize(copy));
        for (size_t b = 0; b < span; ++b)
            if (out[b] != 0x3c) { std::fprintf(stderr, "overlapping submission enqueued part copies\\n"); return 2; }
        storage[n - 1][2].dst_offset = saved_overlap_offset;
        std::printf("PASS: segmented expert parts staging/direct/mixed parity and bounds\\n");
    }

    // Interleaved copy-only diagnostic at representative expert sizes/counts.
    // Host enqueue cost and total wall time are separate, not additive.
    for(int n:{4,16,48}) {
        const size_t bytes=2*1024*1024;
        std::vector<const uint8_t*> src(n);
        for(int i=0;i<n;++i) src[i]=host+(size_t)((i*37)%129)*bytes;
        std::vector<double> wall[3],enqueue[3];
#if defined(_WIN32)
        std::vector<double> cycles[3];
#endif
        for(int rep=0;rep<6;++rep) for(int j=0;j<3;++j) {
            int mode=(rep%2)?2-j:j;
            CK(cudaStreamSynchronize(copy));
#if defined(_WIN32)
            ULONG64 cycle_start=0,cycle_end=0;
            if (!QueryThreadCycleTime(GetCurrentThread(), &cycle_start)) return 3;
#endif
            auto start=std::chrono::steady_clock::now();
            for(int k=0;k<16;++k) CK(strata::core::copy_expert_blobs(device,src.data(),n,bytes,copy,mode));
            auto submitted=std::chrono::steady_clock::now();
#if defined(_WIN32)
            if (!QueryThreadCycleTime(GetCurrentThread(), &cycle_end)) return 3;
#endif
            CK(cudaStreamSynchronize(copy));
            auto end=std::chrono::steady_clock::now();
            if(rep) {
                enqueue[mode].push_back(std::chrono::duration<double,std::milli>(submitted-start).count()/16);
                wall[mode].push_back(std::chrono::duration<double,std::milli>(end-start).count()/16);
#if defined(_WIN32)
                cycles[mode].push_back(double(cycle_end-cycle_start)/16);
#endif
            }
        }
        for(int mode=0;mode<3;++mode) {
            std::sort(wall[mode].begin(),wall[mode].end());std::sort(enqueue[mode].begin(),enqueue[mode].end());
            std::printf("n=%d bytes=%zu mode=%d median_submit_ms=%.4f median_total_ms=%.4f",n,bytes,mode,enqueue[mode][2],wall[mode][2]);
#if defined(_WIN32)
            std::sort(cycles[mode].begin(),cycles[mode].end());
            std::printf(" median_thread_cycles=%.0f",cycles[mode][2]);
#endif
            std::printf("\n");
        }
    }
    // Submission-failure fail-closed checks: staging, direct dst2, and mixed batches must return != cudaSuccess.
    for(int mode:{0,1,2}) {
        const uint8_t* srcs_ok[2]={host, host+64};
        const uint8_t* srcs_bad[2]={host, nullptr};
        const unsigned long long dst2_ok[2]={
            (unsigned long long)(uintptr_t)(device+direct_off),
            (unsigned long long)(uintptr_t)(device+direct_off+64)
        };
        const unsigned long long dst2_mixed[2]={
            (unsigned long long)(uintptr_t)(device+direct_off),
            0ULL
        };
        if (strata::core::copy_expert_blobs(nullptr, srcs_ok, 2, 64, copy, mode, nullptr) == cudaSuccess) {
            std::fprintf(stderr,"expected staging submission failure in mode=%d\n",mode);
            return 2;
        }
        (void) cudaGetLastError();
        if (strata::core::copy_expert_blobs(device, srcs_bad, 2, 64, copy, mode, dst2_ok) == cudaSuccess) {
            std::fprintf(stderr,"expected direct dst2 submission failure in mode=%d\n",mode);
            return 2;
        }
        (void) cudaGetLastError();
        if (strata::core::copy_expert_blobs(nullptr, srcs_ok, 2, 64, copy, mode, dst2_mixed) == cudaSuccess) {
            std::fprintf(stderr,"expected mixed dst2/staging submission failure in mode=%d\n",mode);
            return 2;
        }
        (void) cudaGetLastError();
    }
    std::printf("PASS: submission failure detection cases (staging, direct dst2, mixed)\n");
    CK(cudaEventDestroy(ready)); CK(cudaStreamDestroy(copy)); CK(cudaStreamDestroy(consume));
    CK(cudaFree(device));
#if defined(_WIN32)
    if (registered) { CK(cudaHostUnregister(host)); VirtualFree(host,0,MEM_RELEASE); } else
#endif
    CK(cudaFreeHost(host));
    CK(cudaFreeHost(out));
    return 0;
}
