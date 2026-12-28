#include <ATen/cuda/CUDAGraph.h>
#include <cuda_runtime.h>
#include <cstdio>
#define API extern "C" __declspec(dllexport)
static at::cuda::CUDAGraph *g=nullptr;
API int graph_op(int op){
 try {
  switch(op){
    case 0: c10::cuda::setCurrentCUDAStream(c10::cuda::getStreamFromPool(false,0));break;
    case 1: g=new at::cuda::CUDAGraph(true);g->capture_begin();break;
    case 2: { g->capture_end();size_t n=0;cudaGraphGetNodes(g->raw_cuda_graph(),nullptr,&n);g->instantiate();return (int)n;}
    case 3: g->replay();break;
    case 4: delete g;g=nullptr;break;
    default:return -1;
  }
  return 0;
 }catch(const std::exception &e){fprintf(stderr,"%s\n",e.what());return -1;}
}
