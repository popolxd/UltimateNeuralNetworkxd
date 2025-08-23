#include "dataset.h"
#include "main.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void LoadCifar10(Dataset* dataset)
{
    dataset->imageDims = (ivec2){32, 32};
    dataset->numOfChannels = 3;

    FILE *file;
    
    dataset->testImagesLen = 10000;
    dataset->testLabels = (uint8_t*)malloc(sizeof(uint8_t)*dataset->testImagesLen);
    dataset->testImages = (uint8_t*)malloc(sizeof(uint8_t)*32*32*3*dataset->testImagesLen);

    file = fopen("./dataset/cifar10/test_batch.bin", "rb");
    if (!file) { printf("error opening test batch!\n"); return; }
    for (int i = 0; i < dataset->testImagesLen; i++) {
        fread(&dataset->testLabels[i], sizeof(uint8_t), 1, file);
        fread(&dataset->testImages[i*32*32*3], sizeof(uint8_t), 32*32*3, file);
    }
    fclose(file);

    dataset->trainImagesLen = 50000;
    dataset->trainLabels = (uint8_t*)malloc(sizeof(uint8_t)*dataset->trainImagesLen);
    dataset->trainImages = (uint8_t*)malloc(sizeof(uint8_t)*32*32*3*dataset->trainImagesLen);

    char curFile[35] = "./dataset/cifar10/data_batch_0.bin";
    for (int i = 0; i < 5; i++) {
        curFile[29]++;
        
        file = fopen(curFile, "rb");
        if (!file) { printf("error opening train batch %c!\n", curFile[29]); return; }
        for (int j = 0; j < 10000; j++) {
            fread(&dataset->trainLabels[i*10000 + j], sizeof(uint8_t), 1, file);
            fread(&dataset->trainImages[(i*10000 + j)*32*32*3], sizeof(uint8_t), 32*32*3, file);
        }
    }

    dataset->labelsToText = malloc(sizeof(char)*MAX_STATIC_TEXT*10); // TODO: toto je trash:)
    strcpy(&dataset->labelsToText[0*MAX_STATIC_TEXT], "airplane");
    strcpy(&dataset->labelsToText[1*MAX_STATIC_TEXT], "automobile");
    strcpy(&dataset->labelsToText[2*MAX_STATIC_TEXT], "bird");
    strcpy(&dataset->labelsToText[3*MAX_STATIC_TEXT], "cat");
    strcpy(&dataset->labelsToText[4*MAX_STATIC_TEXT], "deer");
    strcpy(&dataset->labelsToText[5*MAX_STATIC_TEXT], "dog");
    strcpy(&dataset->labelsToText[6*MAX_STATIC_TEXT], "frog");
    strcpy(&dataset->labelsToText[7*MAX_STATIC_TEXT], "horse");
    strcpy(&dataset->labelsToText[8*MAX_STATIC_TEXT], "ship");
    strcpy(&dataset->labelsToText[9*MAX_STATIC_TEXT], "truck");
}

void LoadMnist(Dataset* dataset)
{
    dataset->imageDims = (ivec2){28, 28};
    dataset->numOfChannels = 1;

     // train images
    FILE* file = fopen("./dataset/MNIST/train-images.bin", "rb");
    if (file == NULL) { printf("Error reading train images!\n"); return;}

    int magicNumber;

    fread(&magicNumber, sizeof(int), 1, file);
    fread(&dataset->trainImagesLen, sizeof(int), 1, file);
    fseek(file, sizeof(int)*2, SEEK_CUR);

    magicNumber = __builtin_bswap32(magicNumber);
    dataset->trainImagesLen = __builtin_bswap32(dataset->trainImagesLen);

    if (magicNumber != 2051) { printf("Wrong magic num: %d\n", magicNumber); return;}

    dataset->trainImages = (uint8_t*)malloc(sizeof(uint8_t)*28*28*dataset->trainImagesLen);

    fread(dataset->trainImages, sizeof(uint8_t), 28*28*dataset->trainImagesLen, file);
    fclose(file);

    // test images
    file = fopen("./dataset/MNIST/t10k-images.bin", "rb");
    if (file == NULL) { printf("Error reading test images!\n"); return;}

    fread(&magicNumber, sizeof(int), 1, file);
    fread(&dataset->testImagesLen, sizeof(int), 1, file);
    fseek(file, sizeof(int)*2, SEEK_CUR);

    magicNumber = __builtin_bswap32(magicNumber);
    dataset->testImagesLen = __builtin_bswap32(dataset->testImagesLen);

    if (magicNumber != 2051) { printf("Wrong magic num: %d\n", magicNumber); return;}

    dataset->testImages = (uint8_t*)malloc(sizeof(uint8_t)*28*28*dataset->testImagesLen);

    fread(dataset->testImages, sizeof(uint8_t), 28*28*dataset->testImagesLen, file);
    fclose(file);

    // train labels
    file = fopen("./dataset/MNIST/train-labels.bin", "rb");
    if (file == NULL) { printf("Error opening train labels!\n"); return;}

    fread(&magicNumber, sizeof(int), 1, file);
    fseek(file, sizeof(int), SEEK_CUR);

    magicNumber = __builtin_bswap32(magicNumber);
    if (magicNumber != 2049) { printf("Wrong magic num: %d\n", magicNumber); return;}

    dataset->trainLabels = (uint8_t*)malloc(sizeof(uint8_t)*dataset->trainImagesLen);
    fread(dataset->trainLabels, sizeof(uint8_t), dataset->trainImagesLen, file);
    fclose(file);

    // test labels
    file = fopen("./dataset/MNIST/t10k-labels.bin", "rb");
    if (file == NULL) { printf("Error opening test labels!\n"); return;}

    fread(&magicNumber, sizeof(int), 1, file);
    fseek(file, sizeof(int), SEEK_CUR);

    magicNumber = __builtin_bswap32(magicNumber);
    if (magicNumber != 2049) { printf("Wrong magic num: %d\n", magicNumber); return;}

    dataset->testLabels = (uint8_t*)malloc(sizeof(uint8_t)*dataset->testImagesLen);
    fread(dataset->testLabels, sizeof(uint8_t), dataset->testImagesLen, file);
    fclose(file);

    dataset->labelsToText = malloc(sizeof(char)*MAX_STATIC_TEXT*10);
    strcpy(&dataset->labelsToText[0*MAX_STATIC_TEXT], "zero");
    strcpy(&dataset->labelsToText[1*MAX_STATIC_TEXT], "one");
    strcpy(&dataset->labelsToText[2*MAX_STATIC_TEXT], "two");
    strcpy(&dataset->labelsToText[3*MAX_STATIC_TEXT], "three");
    strcpy(&dataset->labelsToText[4*MAX_STATIC_TEXT], "four");
    strcpy(&dataset->labelsToText[5*MAX_STATIC_TEXT], "five");
    strcpy(&dataset->labelsToText[6*MAX_STATIC_TEXT], "six");
    strcpy(&dataset->labelsToText[7*MAX_STATIC_TEXT], "seven");
    strcpy(&dataset->labelsToText[8*MAX_STATIC_TEXT], "eight");
    strcpy(&dataset->labelsToText[9*MAX_STATIC_TEXT], "nine");
}