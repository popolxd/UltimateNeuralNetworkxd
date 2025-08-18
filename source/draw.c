#include "draw.h"
#include "main.h"
#include "setup.h"
#include "dataset.h"
#include "mymath.h"

#include <stdint.h>
#include <raylib.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

void InitButton(Button* button, Rectangle pos, char* text, Color color)
{
    button->pos = pos;
    button->color = color;
    strcpy(button->text, text);

    float widthOverSize = (float)MeasureText(text, 50) / 50;
    int posSize = (pos.width - 30) / widthOverSize;
    button->textSize = (posSize > (pos.height - 30)) ? pos.height - 30 : posSize;

    button->textPos = (Vector2){pos.x + (pos.width - widthOverSize*button->textSize)/2, pos.y + (pos.height - button->textSize)/2};
}

void DrawButton(Button* button)
{
    DrawRectangleRec(button->pos, button->color);
    DrawText(button->text, button->textPos.x, button->textPos.y, button->textSize, RAYWHITE);
}

void InitState(State* state)
{
    state->buttonsLen = 1; // for now

    InitButton(&state->buttons[0], (Rectangle){0, 820, 250, 100}, "Change image", GRAY);

    state->curScreen = 0;
    state->curImage = 0;
}

void UpdateState(State* state, FFNN* ffnn, Dataset* dataset)
{
    // draw section
    DrawImage(&dataset->testImages[state->curImage*dataset->imageDims.x*dataset->imageDims.y*dataset->numOfChannels], dataset->imageDims, dataset->numOfChannels, (Rectangle){0, 0, 800, 800});

    for (int i = 0; i < state->buttonsLen; i++) {
        DrawButton(&state->buttons[i]);
    }

    // update section
    uint8_t click = IsMouseButtonPressed(MOUSE_BUTTON_LEFT);
    if (click) {
        Vector2 mousePos = GetMousePosition();

        if (state->curScreen == 0) {
            if (IsInsideRec(mousePos, state->buttons[0].pos)) {
                state->curImage = RandInt(0, dataset->testImagesLen);
            }
        }
    }
}

void DrawImage(uint8_t* image, ivec2 imageDims, int numOfChannels, Rectangle target)
{
    if (!(numOfChannels == 1 || numOfChannels == 3)) { printf("Unsupported num of channels! (%d)\n", numOfChannels); return; }

    Vector2 squareSize = {target.width/imageDims.x, target.height/imageDims.y};

    if (numOfChannels == 1) {
        uint8_t squareColor;
        for (int i = 0; i < imageDims.y; i++) {
            for (int j = 0; j < imageDims.x; j++) {
                squareColor = image[i*imageDims.x + j];
                DrawRectangleRec((Rectangle){
                    target.x + j*squareSize.x,
                    target.y + i*squareSize.y,
                    squareSize.x,
                    squareSize.y
                }, (Color){squareColor, squareColor, squareColor, 255});
            }
        }
    } else {
        for (int i = 0; i < imageDims.y; i++) {
            for (int j = 0; j < imageDims.x; j++) {
                DrawRectangleRec((Rectangle){
                    target.x + j*squareSize.x,
                    target.y + i*squareSize.y,
                    squareSize.x,
                    squareSize.y
                }, (Color){image[i*imageDims.x + j], image[imageDims.x*imageDims.y + i*imageDims.x + j], image[2*imageDims.x*imageDims.y + i*imageDims.x + j], 255});
            }
        }
    }
}