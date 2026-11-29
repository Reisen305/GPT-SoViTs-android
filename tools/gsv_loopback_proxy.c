#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

typedef struct {
    int client;
    int upstream;
} Connection;

static int write_all(int fd, const char *data, size_t length) {
    while (length > 0) {
        ssize_t written = send(fd, data, length, MSG_NOSIGNAL);
        if (written < 0 && errno == EINTR) continue;
        if (written <= 0) return -1;
        data += written;
        length -= (size_t)written;
    }
    return 0;
}

static void *relay(void *opaque) {
    Connection *connection = opaque;
    int fds[2] = {connection->client, connection->upstream};
    struct pollfd polls[2] = {
        {fds[0], POLLIN, 0},
        {fds[1], POLLIN, 0},
    };
    free(connection);

    for (;;) {
        int ready = poll(polls, 2, -1);
        if (ready < 0) {
            if (errno == EINTR) continue;
            break;
        }
        int open_directions = 0;
        for (int direction = 0; direction < 2; direction++) {
            if (polls[direction].events == 0) continue;
            open_directions++;
            short events = polls[direction].revents;
            if (events & (POLLERR | POLLNVAL)) {
                open_directions = 0;
                break;
            }
            if (events & (POLLIN | POLLHUP)) {
                char buffer[16384];
                ssize_t count = recv(fds[direction], buffer, sizeof(buffer), 0);
                if (count > 0) {
                    if (write_all(fds[1 - direction], buffer, (size_t)count) < 0) {
                        open_directions = 0;
                        break;
                    }
                } else if (count == 0 || (count < 0 && errno != EINTR)) {
                    shutdown(fds[1 - direction], SHUT_WR);
                    polls[direction].events = 0;
                    open_directions--;
                }
            }
        }
        if (open_directions == 0) break;
    }

    close(fds[0]);
    close(fds[1]);
    return NULL;
}

static int connect_backend(int port, const char *host) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in address = {0};
    address.sin_family = AF_INET;
    address.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &address.sin_addr) != 1) {
        close(fd);
        return -1;
    }
    if (connect(fd, (struct sockaddr *)&address, sizeof(address)) < 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static void wake_gateway(void) {
    pid_t child = fork();
    if (child == 0) {
        execl("/system/bin/cmd", "cmd", "activity", "start", "-f", "0x18000000", "-n",
              "ai.gsv.mobile/.GatewayWakeActivity", (char *)NULL);
        _exit(127);
    }
    if (child > 0) {
        waitpid(child, NULL, 0);
    }
    usleep(300000);
}

int main(int argc, char **argv) {
    int listen_port = argc > 1 ? atoi(argv[1]) : 5000;
    int backend_port = argc > 2 ? atoi(argv[2]) : 5000;
    const char *listen_host = argc > 3 ? argv[3] : "127.0.0.1";
    const char *backend_host = argc > 4 ? argv[4] : "127.0.0.2";
    if (listen_port < 1 || listen_port > 65535 || backend_port < 1 || backend_port > 65535) {
        fprintf(stderr, "usage: %s [listen_port] [backend_port] [listen_host] [backend_host]\n", argv[0]);
        return 2;
    }

    signal(SIGPIPE, SIG_IGN);
    int listener = socket(AF_INET, SOCK_STREAM, 0);
    if (listener < 0) {
        perror("socket");
        return 1;
    }
    int reuse = 1;
    setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

    struct sockaddr_in address = {0};
    address.sin_family = AF_INET;
    address.sin_port = htons((uint16_t)listen_port);
    if (inet_pton(AF_INET, listen_host, &address.sin_addr) != 1) {
        fprintf(stderr, "invalid listen address: %s\n", listen_host);
        close(listener);
        return 2;
    }
    if (bind(listener, (struct sockaddr *)&address, sizeof(address)) < 0 || listen(listener, 64) < 0) {
        perror("listen");
        close(listener);
        return 1;
    }

    for (;;) {
        int client = accept(listener, NULL, NULL);
        if (client < 0) {
            if (errno == EINTR) continue;
            perror("accept");
            continue;
        }
        wake_gateway();
        int upstream = -1;
        /* The app process can be frozen by ColorOS even after wake_gateway().
         * Keep re-waking while retrying, otherwise the request is silently
         * dropped and BVoice falls back to the original voice after 60s. */
        for (int attempt = 0; attempt < 250 && upstream < 0; attempt++) {
            upstream = connect_backend(backend_port, backend_host);
            if (upstream < 0) {
                if (attempt > 0 && attempt % 10 == 0) wake_gateway();
                usleep(100000);
            }
        }
        if (upstream < 0) {
            close(client);
            continue;
        }
        Connection *connection = malloc(sizeof(*connection));
        if (connection == NULL) {
            close(client);
            close(upstream);
            continue;
        }
        connection->client = client;
        connection->upstream = upstream;
        pthread_t thread;
        if (pthread_create(&thread, NULL, relay, connection) != 0) {
            close(client);
            close(upstream);
            free(connection);
            continue;
        }
        pthread_detach(thread);
    }
}
