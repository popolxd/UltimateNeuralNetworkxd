#include "draw.h"
#include "main.h"
#include "setup.h"
#include "dataset.h"
#include "mymath.h"
#include "compute.h"

#include <stdint.h>
#include <raylib.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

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
    state->buttonsLen = 9; // for now

    InitButton(&state->buttons[0], (Rectangle){0, SW*0.3, SW*0.1, SW*0.03}, "Change image", GRAY);
    InitButton(&state->buttons[1], (Rectangle){SW*0.34, 0, SW*0.08, SW*0.03}, "Up", GRAY);
    InitButton(&state->buttons[2], (Rectangle){SW*0.61, 0, SW*0.08, SW*0.03}, "Up", GRAY);
    InitButton(&state->buttons[3], (Rectangle){SW*0.88, 0, SW*0.08, SW*0.03}, "Up", GRAY);
    InitButton(&state->buttons[4], (Rectangle){SW*0.34, SH - SW*0.03, SW*0.08, SW*0.03}, "Down", GRAY);
    InitButton(&state->buttons[5], (Rectangle){SW*0.61, SH - SW*0.03, SW*0.08, SW*0.03}, "Down", GRAY);
    InitButton(&state->buttons[6], (Rectangle){SW*0.88, SH - SW*0.03, SW*0.08, SW*0.03}, "Down", GRAY);
    InitButton(&state->buttons[7], (Rectangle){SW*0.3, SH*0.5 - SW*0.04, SW*0.03, SW*0.08}, "Left", GRAY);
    InitButton(&state->buttons[8], (Rectangle){SW*0.97, SH*0.5 - SW*0.04, SW*0.03, SW*0.08}, "Right", GRAY);

    state->curImage = 0;
    state->answer[0] = '\0';

    state->layerOff = 0;
    for (int i = 0; i < 3; i++) {
        state->eachLayerOff[i] = 0;
    }
}

void UpdateState(State* state, FFNN* ffnn, Dataset* dataset)
{
    // draw section
    DrawRectangle(0, 0, SW*0.3, SW*0.4, (Color){20, 20, 20, 255});
    DrawImage(&dataset->testImages[state->curImage*dataset->imageDims.x*dataset->imageDims.y*dataset->numOfChannels], dataset->imageDims, dataset->numOfChannels, (Rectangle){0, 0, SW*0.3, SW*0.3});

    for (int i = 0; i < state->buttonsLen; i++) {
        DrawButton(&state->buttons[i]);
    }

    DrawFFNN(state, ffnn);

    DrawText(TextFormat("output: %s", state->answer), SW*0.013, SW*0.343, SW*0.013, RAYWHITE);
    DrawText(TextFormat("answer: %s", &dataset->labelsToText[dataset->testLabels[state->curImage]*MAX_STATIC_TEXT]), SW*0.013, SW*0.369, SW*0.013, RAYWHITE);

    DrawLineEx((Vector2){SW*0.3 + 2.0, 0}, (Vector2){SW*0.3 + 2.0, SH}, 4.0, (Color){20, 20, 20, 255});
    // DrawLine(SW*0.3, 0, SW*0.3, SH, (Color){20, 20, 20, 255});

    // update section
    uint8_t click = IsMouseButtonPressed(MOUSE_BUTTON_LEFT);
    if (click) {
        Vector2 mousePos = GetMousePosition();

        if (IsInsideRec(mousePos, state->buttons[0].pos)) {
            state->curImage = RandInt(0, dataset->testImagesLen);

            // uint8_t to float
            float input[dataset->imageDims.x*dataset->imageDims.y*dataset->numOfChannels];
            for (int i = 0; i < dataset->imageDims.x*dataset->imageDims.y*dataset->numOfChannels; i++) {
                input[i] = (float)dataset->testImages[state->curImage*dataset->imageDims.x*dataset->imageDims.y*dataset->numOfChannels + i] / 255.0f;
            }
            ForwardPropFFNN(ffnn, input);

            float maxAct = -100000.0f; int answer;
            for (int i = 0; i < ffnn->layerSizes[ffnn->numOfLayers]; i++) {
                if (ffnn->acts[ffnn->actsOffsets[ffnn->numOfLayers] + i] > maxAct) {
                    maxAct = ffnn->acts[ffnn->actsOffsets[ffnn->numOfLayers] + i];
                    answer = i;
                }
            }
            strcpy(state->answer, &dataset->labelsToText[answer*MAX_STATIC_TEXT]);

        } else if (IsInsideRec(mousePos, state->buttons[7].pos)) { // left
            if (state->layerOff > 0) {
                state->eachLayerOff[2] = state->eachLayerOff[1];
                state->eachLayerOff[1] = state->eachLayerOff[0];
                state->eachLayerOff[0] = 0;
                
                state->layerOff -= 1;
            }

        } else if (IsInsideRec(mousePos, state->buttons[8].pos)) { // right
            if (state->layerOff + 2 < ffnn->numOfLayers) {
                state->eachLayerOff[0] = state->eachLayerOff[1];
                state->eachLayerOff[1] = state->eachLayerOff[2];
                state->eachLayerOff[2] = 0;
                
                state->layerOff += 1;
            }
        }

        for (int i = 0; i < 3; i++) {
            if (IsInsideRec(mousePos, state->buttons[1+i].pos)) { // up buttons
                if (state->eachLayerOff[i] > 0) state->eachLayerOff[i] -= 10;

            } else if (IsInsideRec(mousePos, state->buttons[4+i].pos)) { // down buttons
                if (state->eachLayerOff[i] + 10 < ffnn->layerSizes[state->layerOff+i]) state->eachLayerOff[i] += 10;
            }
        }
    }
}

void DrawFFNN(State* state, FFNN* ffnn) // not as optimal as I would like but ok
{
    for (int i = 0; i < 3; i++) {

        int numOfNeuronsLeft = ffnn->layerSizes[state->layerOff+i] - state->eachLayerOff[i];
        int numDisplayed = (numOfNeuronsLeft < 10) ? numOfNeuronsLeft : 10;

        DrawText(TextFormat("%d/%d", state->layerOff+i+1, ffnn->numOfLayers+1), SW*(0.27*i + 0.425), SW*0.005, SW*0.01, RAYWHITE);
        DrawText(TextFormat("%d-%d\n/%d", state->eachLayerOff[i], state->eachLayerOff[i] + numDisplayed, ffnn->layerSizes[state->layerOff+i]), 
        SW*(0.27*i + 0.425), SH - SW*0.025, SW*0.01, RAYWHITE);

        for (int j = 0; j < numDisplayed; j++) {

            // activations
            float act = ffnn->acts[ffnn->actsOffsets[state->layerOff+i] + state->eachLayerOff[i] + j];
            float actColor = tanhf(act) * 255.0f; // works, if the are no negative activations
            // float actColor = act * 255.0f;

            DrawCircle(SW*(0.27*i + 0.38), SW*0.06 + j*SW*0.048, SW*0.02, (Color){actColor, actColor, actColor, 255});
            DrawCircleLines(SW*(0.27*i + 0.38), SW*0.06 + j*SW*0.048, SW*0.02, WHITE);

            // biases
            if (state->layerOff+i > 0) {
                float bias = ffnn->biases[ffnn->biasesOffsets[state->layerOff+i-1] + state->eachLayerOff[i] + j];
                const char* biasText = TextFormat("%.2f", bias);
                int size = MeasureText(biasText, SW*0.01);

                DrawText(biasText, SW*(0.27*i + 0.38) - size/2, SW*0.055 + j*SW*0.048, SW*0.01, RAYWHITE);
            }

            // weights
            if (i > 0) {
                int prevNumOfNeuronsLeft = ffnn->layerSizes[state->layerOff+i-1] - state->eachLayerOff[i-1];
                int prevNumDisplayed = (prevNumOfNeuronsLeft < 10) ? prevNumOfNeuronsLeft : 10;

                for (int k = 0; k < prevNumDisplayed; k++) {
                    float weight = ffnn->weights[ffnn->weightsOffsets[state->layerOff+i-1] + (state->eachLayerOff[i]+j)*ffnn->layerSizes[state->layerOff+i-1] + state->eachLayerOff[i-1]+k];
                    float tanhWeight = tanhf(weight);
                    Color weightColor;
                    if (tanhWeight > 0) weightColor = (Color){tanhWeight*255, 0, 0, 255};
                    else weightColor = (Color){0, 0, -tanhWeight*255, 255};

                    DrawLineEx((Vector2){SW*(0.27*i + 0.36), SW*0.06 + j*SW*0.048}, (Vector2){SW*(0.27*(i-1) + 0.40), SW*0.06 + k*SW*0.048}, 2.0f, weightColor);
                }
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