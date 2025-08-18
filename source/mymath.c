#include "mymath.h"

#include <stdlib.h>
#include <math.h>
#include <stdint.h>
#include <raylib.h>

float RandFloat(float min, float max)
{
    float t = (float)rand() / RAND_MAX;
    return min + t*(max - min);
}

int RandInt(int min, int maxEx)
{
    return min + rand()%(maxEx - min);
}

uint8_t IsInsideRec(Vector2 vec, Rectangle rec)
{
    return !(vec.x < rec.x || vec.x > rec.x + rec.width || vec.y < rec.y || vec.y > rec.y + rec.height);
}