#include "mymath.h"

#include <stdlib.h>
#include <math.h>

float RandFloat(float min, float max)
{
    float t = (float)rand() / RAND_MAX;
    return min + t*(max - min);
}