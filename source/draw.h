#ifndef DRAW_H
#define DRAW_H

#include "main.h"

#include <stdint.h>
#include <raylib.h>

void DrawImage(uint8_t* image, ivec2 imageDims, int numOfChannels, Rectangle target);

#endif