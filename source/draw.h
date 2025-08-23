#ifndef DRAW_H
#define DRAW_H

#include "main.h"
#include "setup.h"
#include "dataset.h"

#include <stdint.h>
#include <raylib.h>

typedef struct {
    Rectangle pos;
    char text[MAX_STATIC_TEXT];
    Color color;

    // helper variables
    Vector2 textPos;
    int textSize;
} Button;

typedef struct {
    Button buttons[30];
    int buttonsLen;

    // left part of screen
    int curImage;
    char answer[MAX_STATIC_TEXT];

    // right part of screen
    int layerOff;
    int eachLayerOff[3];
} State;

void InitButton(Button* button, Rectangle pos, char* text, Color color);
void DrawButton(Button* button);

void InitState(State* state);
void UpdateState(State* state, FFNN* ffnn, Dataset* dataset);

void DrawFFNN(State* state, FFNN* ffnn);

void DrawImage(uint8_t* image, ivec2 imageDims, int numOfChannels, Rectangle target);

#endif