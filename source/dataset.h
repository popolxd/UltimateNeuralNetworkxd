#ifndef DATASET_H
#define DATASET_H

#include "main.h"
#include <stdint.h>

#define MAX_STATIC_TEXT 20

typedef struct {
    ivec2 imageDims;
    int numOfChannels;

    int trainImagesLen;
    uint8_t* trainLabels;
    uint8_t* trainImages;

    int testImagesLen;
    uint8_t* testLabels;
    uint8_t* testImages;

    // to visualize
    char* labelsToText;
} Dataset;

void LoadCifar10(Dataset* dataset);
void LoadMnist(Dataset* dataset);

#endif