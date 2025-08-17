#include "main.h"
#include "dataset.h"
#include "draw.h"
#include "setup.h"
#include "compute.h"

#include <raylib.h>
#include <stdlib.h>
#include <time.h>
#include <stdio.h>

int SCREEN_WIDTH;
int SCREEN_HEIGHT;
float ELAPSED;

int main(void)
{
    srand(time(NULL));

    SCREEN_WIDTH = 1200;
    SCREEN_HEIGHT = 1000;
    InitWindow(SCREEN_WIDTH, SCREEN_HEIGHT, "Neural networks!");

    int flags = FLAG_VSYNC_HINT | FLAG_MSAA_4X_HINT | FLAG_WINDOW_HIGHDPI | FLAG_WINDOW_RESIZABLE;
    SetWindowState(flags);
 
    // fullscreen
    int display = GetCurrentMonitor();
    int monitorW = GetMonitorWidth(display), monitorH = GetMonitorHeight(display);
    SCREEN_WIDTH = monitorW;
    SCREEN_HEIGHT = monitorH;
    SetWindowSize(SCREEN_WIDTH, SCREEN_HEIGHT);
    ToggleFullscreen();

    SetTargetFPS(60);

    Dataset dataset;
    LoadCifar10(&dataset);
    // LoadMnist(&dataset);

    FFNN network;
    uint8_t actFuncs[3] = {1, 1, 0};
    int layerSizes[4] = {32*32*3, 16, 16, 10};
    InitFFNN(&network, 3, actFuncs, layerSizes);
    // LoadFFNN(&network, "./networks/hello.bin");

    TrainFFNN(&network, &dataset, 50000, 0.05f, 10);
    TestFFNN(&network, &dataset);

    SaveFFNN(&network, "./networks/hello.bin");

    // Main game loop
    while (!WindowShouldClose())
    {
        ELAPSED = GetFrameTime();
        BeginDrawing();
        ClearBackground(BLACK);

        DrawImage(&dataset.trainImages[0*32*32*3], dataset.imageDims, dataset.numOfChannels, (Rectangle){0, 0, 400, 400});

        EndDrawing();
    }

    CloseWindow();

    return 0;
}