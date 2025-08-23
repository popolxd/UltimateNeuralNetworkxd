#include "main.h"
#include "dataset.h"
#include "draw.h"
#include "setup.h"
#include "compute.h"

#include <raylib.h>
#include <stdlib.h>
#include <time.h>
#include <stdio.h>

int SW;
int SH;
float ELAPSED;

int main(void)
{
    srand(time(NULL));

    SW = 1200;
    SH = 1000;
    InitWindow(SW, SH, "Neural networks!");

    int flags = FLAG_VSYNC_HINT | FLAG_MSAA_4X_HINT | FLAG_WINDOW_HIGHDPI | FLAG_WINDOW_RESIZABLE;
    SetWindowState(flags);
 
    // fullscreen
    int display = GetCurrentMonitor();
    int monitorW = GetMonitorWidth(display), monitorH = GetMonitorHeight(display);
    SW = monitorW;
    SH = monitorH;
    SetWindowSize(SW, SH);
    ToggleFullscreen();

    SetTargetFPS(60);

    Dataset dataset;
    LoadCifar10(&dataset);
    // LoadMnist(&dataset);

    FFNN network;
    uint8_t actFuncs[3] = {1, 1, 0};
    int layerSizes[4] = {dataset.imageDims.x*dataset.imageDims.y*dataset.numOfChannels, 25, 20, 10};
    InitCoreFFNN(&network, 3, actFuncs, layerSizes);
    InitWBFFNN(&network);

    // LoadFFNN(&network, "./networks/hello.bin");
    // LoadFFNN(&network, "./networks/cr25-20-40.bin");

    // TrainFFNN(&network, &dataset, 60000, 0.005f, 20);
    // TestFFNN(&network, &dataset);

    // SelectionGridSearch(&network, &dataset, 4);

    // SaveFFNN(&network, "./networks/hello.bin");

    State state;
    InitState(&state);
    
    // Main game loop
    while (!WindowShouldClose())
    {
        ELAPSED = GetFrameTime();
        BeginDrawing();
        ClearBackground(BLACK);

        UpdateState(&state, &network, &dataset);

        EndDrawing();
    }

    CloseWindow();

    FreeFFNN(&network);

    return 0;
}