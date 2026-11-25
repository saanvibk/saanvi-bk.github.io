#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>

int main() {
    size_t size = 100 * 1024 * 1024;

    char *buffer = malloc(size);

    printf("PID = %d\n", getpid());

    sleep(10);

    memset(buffer, 1, size);

    printf("Touched memory\n");

    sleep(60);

    free(buffer);

    return 0;
}