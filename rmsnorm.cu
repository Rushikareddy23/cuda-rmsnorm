#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
using std::vector;
constexpr float eps=1e-5f;
vector<float> reference(const vector<float>& x,const vector<float>& w){
    int n=w.size();
    vector<float> y(x.size());
    for(size_t i=0;i<x.size();i+=n){
        double s=0;
        for(int j=0;j<n;j++) s+=double(x[i+j])*x[i+j];
        double scale=1/std::sqrt(s/n+eps);
        for(int j=0;j<n;j++) y[i+j]=x[i+j]*scale*w[j];
    }
    return y;
}
void check(bool ok){if(!ok){fprintf(stderr,"Validation failed\n");exit(1);}}
void selftest(){
    check(reference({0,0},{2,3})==vector<float>({0,0}));
    auto v=reference({3,-4,1,1},{1,2});
    check(fabs(v[0]-3/sqrt(12.5+eps))<1e-6);
    check(fabs(v[1]+8/sqrt(12.5+eps))<1e-6);
    check(fabs(v[3]-2/sqrt(1.+eps))<1e-6);
    check(fabs(reference({-2},{0.5})[0]+1/sqrt(4.+eps))<1e-6);
    fprintf(stderr,"CPU reference checks passed\n");
}
#ifdef CPU_ONLY
int main(){selftest();}
#else
#include <cuda_runtime.h>
#define CUDA(expr) do { cudaError_t err=(expr); if(err!=cudaSuccess){fprintf(stderr,"line %d: %s\n",__LINE__,cudaGetErrorString(err));exit(2);} }while(0)
constexpr int B=256;
__global__ void serialRow(const float* x,const float* w,float* y,int rows,int n){
    int r=blockIdx.x*blockDim.x+threadIdx.x;
    if(r>=rows)return;
    size_t i=size_t(r)*n;
    float s=0;
    for(int j=0;j<n;j++) s+=x[i+j]*x[i+j];
    float a=rsqrtf(s/n+eps);
    for(int j=0;j<n;j++) y[i+j]=x[i+j]*a*w[j];
}
__device__ float warpSum(float v){
    for(int d=16;d;d/=2) v+=__shfl_down_sync(0xffffffffu,v,d);
    return v;
}
// Launch exactly B threads. Every lane participates, including zero-filled tails.
__global__ void blockRow(const float* x,const float* w,float* y,int n){
    __shared__ float partial[B/32];
    int t=threadIdx.x;size_t i=size_t(blockIdx.x)*n;
    float s=0;
    for(int j=t;j<n;j+=B) s+=x[i+j]*x[i+j];
    s=warpSum(s);
    if(t%32==0) partial[t/32]=s;
    __syncthreads();
    if(t<32){
        float total=warpSum(t<B/32?partial[t]:0.f);
        if(t==0) partial[0]=rsqrtf(total/n+eps);
    }
    __syncthreads();
    for(int j=t;j<n;j+=B)y[i+j]=x[i+j]*partial[0]*w[j];
}
void run(int rows,int n,bool zero=false){
    size_t count=size_t(rows)*n,bytes=count*sizeof(float);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2,2);
    vector<float> x(count),w(n),out(count);
    for(auto& v:x)v=zero?0:dist(rng);
    for(auto& v:w)v=dist(rng);
    auto ref=reference(x,w);
    float *dx,*dw,*dy;
    CUDA(cudaMalloc(&dx,bytes));CUDA(cudaMalloc(&dy,bytes));CUDA(cudaMalloc(&dw,n*sizeof(float)));
    CUDA(cudaMemcpy(dx,x.data(),bytes,cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(dw,w.data(),n*sizeof(float),cudaMemcpyHostToDevice));
    cudaEvent_t start,end;
    CUDA(cudaEventCreate(&start));CUDA(cudaEventCreate(&end));
    auto launch=[&](int k){
        if(k)blockRow<<<rows,B>>>(dx,dw,dy,n);
        else serialRow<<<(rows+B-1)/B,B>>>(dx,dw,dy,rows,n);
    };
    float error[2]={},ms[2]={};
    for(int k=0;k<2;k++){
        CUDA(cudaMemset(dy,255,bytes)); // NaNs expose unwritten outputs
        launch(k);CUDA(cudaGetLastError());
        CUDA(cudaMemcpy(out.data(),dy,bytes,cudaMemcpyDeviceToHost));
        for(size_t i=0;i<count;i++){
            float e=std::abs(out[i]-ref[i]);
            check(std::isfinite(out[i]) && e<=1e-5f+1e-4f*std::abs(ref[i]));
            error[k]=std::max(error[k],e);
        }
        for(int i=0;i<5;i++)launch(k);
    }
    if(rows>=128){
        vector<float> samples[2];
        for(int trial=0;trial<9;trial++)for(int p=0;p<2;p++){
            int k=(trial+p)%2;
            CUDA(cudaEventRecord(start));
            for(int j=0;j<10;j++)launch(k);
            CUDA(cudaGetLastError());CUDA(cudaEventRecord(end));CUDA(cudaEventSynchronize(end));
            float elapsed;CUDA(cudaEventElapsedTime(&elapsed,start,end));
            samples[k].push_back(elapsed/10);
        }
        for(int k=0;k<2;k++){
            std::sort(samples[k].begin(),samples[k].end());ms[k]=samples[k][4];check(ms[k]>0);
        }
        printf("%d,%d,%.7f,%.7f,%.3f,%.8g,%.8g\n",rows,n,ms[0],ms[1],ms[0]/ms[1],error[0],error[1]);
    }
    CUDA(cudaEventDestroy(start));CUDA(cudaEventDestroy(end));
    CUDA(cudaFree(dx));CUDA(cudaFree(dw));CUDA(cudaFree(dy));
}
int main(){
    selftest();
    cudaDeviceProp prop{};CUDA(cudaGetDeviceProperties(&prop,0));
    fprintf(stderr,"GPU: %s\n",prop.name);
    run(1,1);run(7,33,true);run(17,255);run(31,257);run(3,4097);
    puts("rows,width,serial_ms,block_ms,speedup,serial_max_abs_error,block_max_abs_error");
    for(int r:{128,2048})for(int n:{768,2048,4096})run(r,n);
    fprintf(stderr,"All GPU checks passed\n");
}
#endif
