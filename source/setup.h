#ifndef SETUP_H
#define SETUP_H

#include <stdint.h>

typedef struct {
    int numOfLayers; // without input layer
    uint8_t* actFuncs;
    int* layerSizes; // with input layer

    float* weights;
    float* biases;

    // helper variables
    int* weightsOffsets;
    int* biasesOffsets;
    int* actsOffsets;

    int maxLayerSize; // without input

    // buffers for learning and training
    float* weightsGrads;
    float* biasesGrads;
    float* acts;
    float* da_dzs;
} FFNN;

void SaveFFNN(FFNN* ffnn, char* fileName);
void LoadFFNN(FFNN* ffnn, char* fileName);

void FreeFFNN(FFNN* ffnn);

void InitWBFFNN(FFNN* ffnn); // for layers with ReLU - He, for sigmoid - Xavier
void CopyWBFFNN(FFNN* from, FFNN* to);

void InitCoreFFNN(FFNN* ffnn, int numOfLayers, uint8_t* actFuncs, int* layerSizes);

#endif