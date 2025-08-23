#ifndef COMPUTE_H
#define COMPUTE_H

#include "setup.h"
#include "dataset.h"

#include <raylib.h>

void OneLayerPropSigmoid(float* weights, float* biases, float* prevActs, int prevActsLen, float* nextActs, int nextActsLen, float* da_dzs);
void OneLayerPropReLU(float* weights, float* biases, float* prevActs, int prevActsLen, float* nextActs, int nextActsLen, float* da_dzs);

void ForwardPropFFNN(FFNN* ffnn, float* input);

void OneLayerBackProp(float* leftActs, float* dc_das, float* da_dzs, float* weights, int leftLen, int rightLen, float* weightsGrads, float* biasesGrads, float* nextDc_das);
void BackPropFFNN(FFNN* ffnn, float* desiredOutput);

void TrainFFNN(FFNN* ffnn, Dataset* dataset, int numOfIter, float learningRate, int batchSize);
float TestFFNN(FFNN* ffnn, Dataset* dataset);

void SelectionGridSearch(FFNN* ffnn, Dataset* dataset, int numOfIter);
#endif