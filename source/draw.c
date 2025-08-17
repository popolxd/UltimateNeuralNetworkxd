#include "draw.h"
#include "main.h"

#include <stdint.h>
#include <raylib.h>
#include <stdio.h>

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