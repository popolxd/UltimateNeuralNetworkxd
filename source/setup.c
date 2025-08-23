#include "setup.h"
#include "mymath.h"

#include <stdlib.h>
#include <stdio.h>
#include <math.h>

void SaveFFNN(FFNN* ffnn, char* fileName)
{
    FILE* file = fopen(fileName, "wb");
    if (!file) { printf("couldn't save FFNN to %s\n", fileName); return; }

    fwrite(&ffnn->numOfLayers, sizeof(int), 1, file);
    fwrite(ffnn->actFuncs, sizeof(uint8_t), ffnn->numOfLayers, file);
    fwrite(ffnn->layerSizes, sizeof(int), ffnn->numOfLayers+1, file);
    
    int weightsSize = 0, biasesSize = 0;
    for (int i = 1; i <= ffnn->numOfLayers; i++) {
        weightsSize += ffnn->layerSizes[i]*ffnn->layerSizes[i-1];
        biasesSize += ffnn->layerSizes[i];
    }

    fwrite(ffnn->weights, sizeof(float), weightsSize, file);
    fwrite(ffnn->biases, sizeof(float), biasesSize, file);
}

void LoadFFNN(FFNN* ffnn, char* fileName)
{
    FILE* file = fopen(fileName, "rb");
    if (!file) { printf("couldn't load FFNN from %s\n", fileName); return; }

    fread(&ffnn->numOfLayers, sizeof(int), 1, file);

    ffnn->actFuncs = (uint8_t*)malloc(sizeof(uint8_t)*ffnn->numOfLayers);
    fread(ffnn->actFuncs, sizeof(uint8_t), ffnn->numOfLayers, file);
    ffnn->layerSizes = (int*)malloc(sizeof(int)*(ffnn->numOfLayers+1));
    fread(ffnn->layerSizes, sizeof(int), ffnn->numOfLayers+1, file);

    // helper variables
    ffnn->weightsOffsets = (int*)malloc(sizeof(int)*ffnn->numOfLayers);
    ffnn->biasesOffsets = (int*)malloc(sizeof(int)*ffnn->numOfLayers);
    ffnn->actsOffsets = (int*)malloc(sizeof(int)*(ffnn->numOfLayers+1));

    ffnn->actsOffsets[0] = 0;

    int weightsSize = 0, biasesSize = 0;
    ffnn->maxLayerSize = 0;
    for (int i = 0; i < ffnn->numOfLayers; i++) {
        if (ffnn->layerSizes[i+1] > ffnn->maxLayerSize) ffnn->maxLayerSize = ffnn->layerSizes[i+1];

        ffnn->weightsOffsets[i] = weightsSize;
        ffnn->biasesOffsets[i] = biasesSize;

        ffnn->actsOffsets[i+1] = ffnn->biasesOffsets[i] + ffnn->layerSizes[0];

        weightsSize += ffnn->layerSizes[i+1]*ffnn->layerSizes[i];
        biasesSize += ffnn->layerSizes[i+1];
    }

    ffnn->weights = (float*)malloc(sizeof(float)*weightsSize);
    fread(ffnn->weights, sizeof(float), weightsSize, file);
    ffnn->biases = (float*)malloc(sizeof(float)*biasesSize);
    fread(ffnn->biases, sizeof(float), biasesSize, file);

    ffnn->weightsGrads = (float*)malloc(sizeof(float)*weightsSize);
    ffnn->biasesGrads = (float*)malloc(sizeof(float)*biasesSize);
    ffnn->acts = (float*)malloc(sizeof(float)*(biasesSize + ffnn->layerSizes[0]));
    ffnn->da_dzs = (float*)malloc(sizeof(float)*biasesSize);
}

void FreeFFNN(FFNN* ffnn)
{
    free(ffnn->actFuncs); free(ffnn->layerSizes); free(ffnn->weights); free(ffnn->biases);
    free(ffnn->weightsOffsets); free(ffnn->biasesOffsets); free(ffnn->actsOffsets);
    free(ffnn->weightsGrads); free(ffnn->biasesGrads); free(ffnn->acts); free(ffnn->da_dzs);
}

void InitWBFFNN(FFNN* ffnn) // for layers with ReLU - He, for sigmoid - Xavier
{
    // weights
    int curInd = 0;

    for (int i = 0; i < ffnn->numOfLayers; i++) {
        float range;

        switch (ffnn->actFuncs[i]) {
            case 0: // sigmoid
                range = sqrtf(6.0f / (ffnn->layerSizes[i] + ffnn->layerSizes[i+1])); break;
            default: // ReLU for now
                range = sqrtf(6.0f / ffnn->layerSizes[i]); break;
        }

        for (int j = 0; j < ffnn->layerSizes[i+1]*ffnn->layerSizes[i]; j++) {
            ffnn->weights[curInd + j] = RandFloat(-range, range);
        }
        curInd += ffnn->layerSizes[i+1]*ffnn->layerSizes[i];
    }

    // biases
    int biasesSize = ffnn->biasesOffsets[ffnn->numOfLayers-1] + ffnn->layerSizes[ffnn->numOfLayers];
    for (int i = 0; i < biasesSize; i++) {
        ffnn->biases[i] = 0.0f;
    }
}

void CopyWBFFNN(FFNN* from, FFNN* to)
{
    int weightSize = from->weightsOffsets[from->numOfLayers-1] + from->layerSizes[from->numOfLayers]*from->layerSizes[from->numOfLayers-1];
    for (int i = 0; i < weightSize; i++) {
        to->weights[i] = from->weights[i];
    }

    int biasesSize = from->biasesOffsets[from->numOfLayers-1] + from->layerSizes[from->numOfLayers];
    for (int i = 0; i < biasesSize; i++) {
        to->biases[i] = from->biases[i];
    }
}

void InitCoreFFNN(FFNN* ffnn, int numOfLayers, uint8_t* actFuncs, int* layerSizes)
{
    ffnn->numOfLayers = numOfLayers;

    ffnn->actFuncs = (uint8_t*)malloc(sizeof(uint8_t)*numOfLayers);
    for (int i = 0; i < numOfLayers; i++) {
        ffnn->actFuncs[i] = actFuncs[i];
    }

    ffnn->layerSizes = (int*)malloc(sizeof(int)*(numOfLayers+1));
    for (int i = 0; i <= numOfLayers; i++) {
        ffnn->layerSizes[i] = layerSizes[i];
    }

    // helper variables
    ffnn->weightsOffsets = (int*)malloc(sizeof(int)*numOfLayers);
    ffnn->biasesOffsets = (int*)malloc(sizeof(int)*numOfLayers);
    ffnn->actsOffsets = (int*)malloc(sizeof(int)*(numOfLayers+1)); ffnn->actsOffsets[0] = 0;

    int weightsSize = 0, biasesSize = 0;
    ffnn->maxLayerSize = 0;
    for (int i = 0; i < numOfLayers; i++) {
        if (layerSizes[i+1] > ffnn->maxLayerSize) ffnn->maxLayerSize = layerSizes[i+1];

        ffnn->weightsOffsets[i] = weightsSize;
        ffnn->biasesOffsets[i] = biasesSize;
        ffnn->actsOffsets[i+1] = biasesSize + ffnn->layerSizes[0];

        weightsSize += layerSizes[i+1]*layerSizes[i];
        biasesSize += layerSizes[i+1];
    }

    ffnn->weights = (float*)malloc(sizeof(float)*weightsSize);
    ffnn->biases = (float*)malloc(sizeof(float)*biasesSize);

    ffnn->weightsGrads = (float*)malloc(sizeof(float)*weightsSize);
    ffnn->biasesGrads = (float*)malloc(sizeof(float)*biasesSize);
    ffnn->acts = (float*)malloc(sizeof(float)*(biasesSize + layerSizes[0]));
    ffnn->da_dzs = (float*)malloc(sizeof(float)*biasesSize);
}