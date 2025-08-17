#include "compute.h"
#include "setup.h"
#include "mymath.h"
#include "dataset.h"

#include <raylib.h>
#include <stdlib.h>
#include <math.h>
#include <stdio.h>

void OneLayerPropSigmoid(float* weights, float* biases, float* prevActs, int prevActsLen, float* nextActs, int nextActsLen, float* da_dzs)
{
    for (int i = 0; i < nextActsLen; i++) {
        // z
        nextActs[i] = 0.0f;
        for (int j = 0; j < prevActsLen; j++) {
            nextActs[i] += prevActs[j]*weights[i*prevActsLen + j];
        }
        nextActs[i] += biases[i];
        //
        nextActs[i] = 1.0f / (1.0f + expf(-nextActs[i]));
        da_dzs[i] = nextActs[i] * (1 - nextActs[i]);
    }
}

void OneLayerPropReLU(float* weights, float* biases, float* prevActs, int prevActsLen, float* nextActs, int nextActsLen, float* da_dzs)
{
    for (int i = 0; i < nextActsLen; i++) {
        // z
        nextActs[i] = 0.0f;
        for (int j = 0; j < prevActsLen; j++) {
            nextActs[i] += prevActs[j]*weights[i*prevActsLen + j];
        }
        nextActs[i] += biases[i];
        //
        nextActs[i] = (nextActs[i] > 0.0f) ? nextActs[i] : 0.0f;
        da_dzs[i] = (nextActs[i] > 0.0f) ? 1.0f : 0.0f;
    }
}

void ForwardPropFFNN(FFNN* ffnn, float* input, float* acts, float* da_dzs)
{
    for (int i = 0; i < ffnn->layerSizes[0]; i++) {
        acts[i] = input[i];
    }

    for (int i = 0; i < ffnn->numOfLayers; i++) {
        switch (ffnn->actFuncs[i]) {
            case 0:
                OneLayerPropSigmoid(&ffnn->weights[ffnn->weightsOffsets[i]], &ffnn->biases[ffnn->biasesOffsets[i]], 
                    &acts[ffnn->actsOffsets[i]], ffnn->layerSizes[i], &acts[ffnn->actsOffsets[i+1]], ffnn->layerSizes[i+1], &da_dzs[ffnn->biasesOffsets[i]]);
                break;
            default:
                OneLayerPropReLU(&ffnn->weights[ffnn->weightsOffsets[i]], &ffnn->biases[ffnn->biasesOffsets[i]], 
                    &acts[ffnn->actsOffsets[i]], ffnn->layerSizes[i], &acts[ffnn->actsOffsets[i+1]], ffnn->layerSizes[i+1], &da_dzs[ffnn->biasesOffsets[i]]);
                break;   
        }
    }
}

void OneLayerBackProp(float* leftActs, float* dc_das, float* da_dzs, float* weights, int leftLen, int rightLen, float* weightsGrads, float* biasesGrads, float* nextDc_das)
{
    for (int i = 0; i < leftLen; i++) {
        nextDc_das[i] = 0.0f;
    }

    for (int i = 0; i < rightLen; i++) {
        biasesGrads[i] += dc_das[i] * da_dzs[i];
        for (int j = 0; j < leftLen; j++) {
            weightsGrads[i*leftLen + j] += dc_das[i] * da_dzs[i] * leftActs[j];
            nextDc_das[j] += dc_das[i] * da_dzs[i] * weights[i*leftLen + j];
        }
    }
}

void BackPropFFNN(FFNN* ffnn, float* desiredOutput, float* acts, float* da_dzs, float* weightsGrads, float* biasesGrads)
{
    float dc_da_1[ffnn->maxLayerSize], dc_da_2[ffnn->maxLayerSize];

    float* input = dc_da_1; float* output = dc_da_2; float* temp;
    for (int i = 0; i < ffnn->layerSizes[ffnn->numOfLayers]; i++) { // first dc_das
        input[i] = 2*(acts[ffnn->actsOffsets[ffnn->numOfLayers] + i] - desiredOutput[i]);
    }

    for (int i = ffnn->numOfLayers-1; i > 0; i--) { // without first layer
        OneLayerBackProp(&acts[ffnn->actsOffsets[i]], input, &da_dzs[ffnn->biasesOffsets[i]], &ffnn->weights[ffnn->weightsOffsets[i]], ffnn->layerSizes[i], ffnn->layerSizes[i+1],
        &weightsGrads[ffnn->weightsOffsets[i]], &biasesGrads[ffnn->biasesOffsets[i]], output);

        // switching input and output
        temp = input; input = output; output = temp;
    }

    // first layer (no need to calculate output dc_das) (maybe unnessessary, but it should be faster this way) (no need for offsets, they are all 0)
    for (int i = 0; i < ffnn->layerSizes[1]; i++) {
        biasesGrads[i] += input[i] * da_dzs[i]; // vlastne dc_dz
        for (int j = 0; j < ffnn->layerSizes[0]; j++) {
            weightsGrads[i*ffnn->layerSizes[0] + j] += input[i] * da_dzs[i] * acts[j];
        }
    }
}

void TrainFFNN(FFNN* ffnn, Dataset* dataset, int numOfIter, float learningRate, int batchSize)
{
    if (dataset->imageDims.x*dataset->imageDims.y*dataset->numOfChannels != ffnn->layerSizes[0]) { printf("Input size of FFNN not compatible with dataset!\n"); return; }

    int weightsSize = ffnn->weightsOffsets[ffnn->numOfLayers-1] + ffnn->layerSizes[ffnn->numOfLayers]*ffnn->layerSizes[ffnn->numOfLayers-1]; // TODO: daj to do helper variables
    int biasesSize = ffnn->biasesOffsets[ffnn->numOfLayers-1] + ffnn->layerSizes[ffnn->numOfLayers];

    float* weightsGrads = (float*)malloc(sizeof(float)*weightsSize);
    float* biasesGrads = (float*)malloc(sizeof(float)*biasesSize);

    float* acts = (float*)malloc(sizeof(float)*(biasesSize + ffnn->layerSizes[0]));
    float* da_dzs = (float*)malloc(sizeof(float)*biasesSize);

    for (int i = 0; i < weightsSize; i++) { weightsGrads[i] = 0.0f; }
    for (int i = 0; i < biasesSize; i++) { biasesGrads[i] = 0.0f; }

    float inputImage[ffnn->layerSizes[0]], desiredOutput[ffnn->layerSizes[ffnn->numOfLayers]];
    for (int i = 0; i < numOfIter; i++) {
        // convert uint8_t input image to float
        for (int j = 0; j < ffnn->layerSizes[0]; j++) {
            inputImage[j] = (float)dataset->trainImages[(i % dataset->trainImagesLen)*ffnn->layerSizes[0] + j] / 255.0f;
        }

        // forming desired output
        for (int j = 0; j < ffnn->layerSizes[ffnn->numOfLayers]; j++) {
            desiredOutput[j] = 0.0f;
        }
        desiredOutput[dataset->trainLabels[i % dataset->trainImagesLen]] = 1.0f;
        
        ForwardPropFFNN(ffnn, inputImage, acts, da_dzs);
        BackPropFFNN(ffnn, desiredOutput, acts, da_dzs, weightsGrads, biasesGrads);

        if ((i+1) % batchSize == 0) { // updating weights and biases
            for (int j = 0; j < weightsSize; j++) {
                ffnn->weights[j] -= weightsGrads[j] * learningRate / batchSize;
                weightsGrads[j] = 0.0f;
            }
            for (int j = 0; j < biasesSize; j++) {
                ffnn->biases[j] -= biasesGrads[j] * learningRate / batchSize;
                biasesGrads[j] = 0.0f;
            }
        }
    }

    free(weightsGrads); free(biasesGrads); free(acts); free(da_dzs);
}

void TestFFNN(FFNN* ffnn, Dataset* dataset) // right answers calculation is a little too specific for this type of FFNN
{
    float totalCost = 0.0f;
    int rightAnswers = 0;

    int biasesSize = ffnn->biasesOffsets[ffnn->numOfLayers-1] + ffnn->layerSizes[ffnn->numOfLayers];

    float* acts = (float*)malloc(sizeof(float)*(biasesSize + ffnn->layerSizes[0]));
    float* da_dzs = (float*)malloc(sizeof(float)*biasesSize);

    float diff, highestAct; int answer;
    float inputImage[ffnn->layerSizes[0]], desiredOutput[ffnn->layerSizes[ffnn->numOfLayers]];
    for (int i = 0; i < dataset->testImagesLen; i++) {
        // convert uint8_t input image to float
        for (int j = 0; j < ffnn->layerSizes[0]; j++) {
            inputImage[j] = (float)dataset->testImages[i*ffnn->layerSizes[0] + j] / 255.0f;
        }

        // forming desired output
        for (int j = 0; j < ffnn->layerSizes[ffnn->numOfLayers]; j++) {
            desiredOutput[j] = 0.0f;
        }
        desiredOutput[dataset->testLabels[i]] = 1.0f;

        ForwardPropFFNN(ffnn, inputImage, acts, da_dzs);

        // evaluating
        highestAct = -1000000.0f;
        for (int j = 0; j < ffnn->layerSizes[ffnn->numOfLayers]; j++) {
            diff = acts[ffnn->actsOffsets[ffnn->numOfLayers] + j] - desiredOutput[j];
            totalCost += diff*diff;

            if (acts[ffnn->actsOffsets[ffnn->numOfLayers] + j] > highestAct) {
                highestAct = acts[ffnn->actsOffsets[ffnn->numOfLayers] + j];
                answer = j;
            }
        }
        if (answer == dataset->testLabels[i]) rightAnswers++;

    }

    for (int i = 0; i < ffnn->layerSizes[ffnn->numOfLayers]; i++) {
        printf("%f ", acts[ffnn->actsOffsets[ffnn->numOfLayers] + i]);
    }
    printf("\n");

    free(acts); free(da_dzs);
    printf("average cost: %f\naccuracy: %f%%\n", totalCost / dataset->testImagesLen, (float)rightAnswers / dataset->testImagesLen * 100.0f);
}