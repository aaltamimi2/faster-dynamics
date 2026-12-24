// for the graph check only: a captured graph is presented as one chain in the order of its launches
#pragma once
#include "cuda_runtime.h"
struct CUgraphNode_st { int i; };
using cudaGraphNode_t = CUgraphNode_st*;
enum cudaGraphNodeType { cudaGraphNodeTypeKernel = 0, cudaGraphNodeTypeGraph = 9 };
inline cudaGraphNode_t orionNode(std::size_t i) { static std::vector<CUgraphNode_st*> all; while (all.size() <= i) all.push_back(new CUgraphNode_st{ int(all.size()) }); return all[i]; }
inline cudaError_t cudaGraphNodeGetType(cudaGraphNode_t, cudaGraphNodeType* t) { *t = cudaGraphNodeTypeKernel; return cudaSuccess; }
inline cudaError_t cudaGraphGetNodes(cudaGraph_t g, cudaGraphNode_t* n, std::size_t* count) { const std::size_t m = g->ops.size(); if (n) for (std::size_t i = 0; i < std::min(m, *count); ++i) n[i] = orionNode(i); *count = m; return cudaSuccess; }
inline cudaError_t cudaGraphGetEdges(cudaGraph_t g, cudaGraphNode_t* a, cudaGraphNode_t* b, std::size_t* count) { const std::size_t m = g->ops.empty() ? 0 : g->ops.size() - 1; if (a) for (std::size_t i = 0; i < std::min(m, *count); ++i) a[i] = orionNode(i), b[i] = orionNode(i + 1); *count = m; return cudaSuccess; }
