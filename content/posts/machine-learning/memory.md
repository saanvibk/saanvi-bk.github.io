## Allocating and Touching Memory

Let's see what actually happens when a program allocates a large amount of memory.

Consider the following C program:

```c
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
```

Here, we request **100 MB** of memory using `malloc()`:

```c
size_t size = 100 * 1024 * 1024;
char *buffer = malloc(size);
```

The program then waits for 10 seconds before accessing the allocated memory.

```c
sleep(10);
```

After that, `memset()` writes `1` to every byte of the allocated region:

```c
memset(buffer, 1, size);
```

### Running the Program

I compiled the program using:

```bash
gcc memory.c -o mem
```

Then I ran it:

```bash
./mem
```

The program printed its process ID:

```text
PID = 522121
```

While the program was running, I inspected its memory usage through:

```bash
cat /proc/522121/status | grep -E 'VmSize|VmRSS|VmData|RssAnon'
```

### Before Touching the Memory

Before `memset()` executed, the output was:

```text
VmSize:   104904 kB
VmRSS:       516 kB
RssAnon:              68 kB
VmData:   102580 kB
```

Notice that `VmData` is already around **100 MB**, but `VmRSS` is only about **516 kB**.

### After Touching the Memory

After the program executed:

```c
memset(buffer, 1, size);
```

I checked the process again:

```bash
cat /proc/522121/status | grep -E 'VmSize|VmRSS|VmData|RssAnon'
```

This time the output was:

```text
VmSize:   104904 kB
VmRSS:    103936 kB
RssAnon:          102420 kB
VmData:   102580 kB
```

Now `VmRSS` has increased to approximately **104 MB**, and `RssAnon` is approximately **100 MB**.

### What happened?

The interesting part is that `VmSize` remained almost unchanged:

```text
Before: 104904 kB
After:  104904 kB
```

But `VmRSS` changed dramatically:

```text
Before:     516 kB
After:  103936 kB
```

This happens because the virtual memory region allocated by `malloc()` does not mean that all of those pages are immediately resident in physical RAM.

When `memset()` writes to the allocated memory, the process actually accesses those pages. Linux then makes the required pages resident in physical memory.

So the experiment can be summarized as:

```text
malloc(100 MB)
      │
      ▼
Virtual memory region exists
      │
      │  VmSize ≈ 102 MB
      │
      ▼
Memory has not been fully touched
      │
      │  VmRSS ≈ 516 kB
      │
      ▼
memset(buffer, 1, size)
      │
      ▼
Pages are accessed
      │
      ▼
Pages become resident in RAM
      │
      │  VmRSS ≈ 104 MB
      ▼
```

This demonstrates an important distinction in Linux memory management:

> **Virtual memory size and physical memory actually resident in RAM are not the same thing.**

`VmSize` tells us about the process's virtual address space, while `VmRSS` tells us approximately how much of the process's memory is currently resident in physical RAM.