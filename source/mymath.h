#ifndef MYMATH_H
#define MYMATH_H

#define E 2.71828182846f

#include <raylib.h>
#include <stdint.h>

float RandFloat(float min, float max);
int RandInt(int min, int maxEx);

uint8_t IsInsideRec(Vector2 vec, Rectangle rec);

#endif