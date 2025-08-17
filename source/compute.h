#ifndef COMPUTE_H
#define COMPUTE_H

#include "setup.h"
#include "dataset.h"

#include <raylib.h>

void OneLayerPropSigmoid(float* weights, float* biases, float* prevActs, int prevActsLen, float* nextActs, int nextActsLen, float* da_dzs);
void OneLayerPropReLU(float* weights, float* biases, float* prevActs, int prevActsLen, float* nextActs, int nextActsLen, float* da_dzs);

void ForwardPropFFNN(FFNN* ffnn, float* input, float* acts, float* da_dzs);

void OneLayerBackProp(float* leftActs, float* dc_das, float* da_dzs, float* weights, int leftLen, int rightLen, float* weightsGrads, float* biasesGrads, float* nextDc_das);
void BackPropFFNN(FFNN* ffnn, float* desiredOutput, float* acts, float* da_dzs, float* weightsGrads, float* biasesGrads);

void TrainFFNN(FFNN* ffnn, Dataset* dataset, int numOfIter, float learningRate, int batchSize);
void TestFFNN(FFNN* ffnn, Dataset* dataset);
#endif