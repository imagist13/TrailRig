// Command trailrigd runs the TrailRig static-shard control plane.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"syscall"
	"time"

	"github.com/trailrig/trailrig/go/internal/control"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintf(os.Stderr, "trailrigd: %v\n", err)
		os.Exit(1)
	}
}

func run() error {
	var (
		storePath = flag.String("store", "trailrigd.db", "SQLite database path")
		host      = flag.String("host", "127.0.0.1", "listen host")
		port      = flag.Int("port", 8765, "listen port; 0 picks a free port")
		token     = flag.String("token", os.Getenv("TRAILRIG_COORDINATOR_TOKEN"),
			"optional bearer token for API requests")
		readyFile = flag.String("ready-file", "", "file to write the bound address to")
	)
	flag.Parse()

	logger := slog.New(slog.NewTextHandler(os.Stdout, nil))
	store, err := control.OpenStore(*storePath)
	if err != nil {
		return err
	}
	defer store.Close()

	listener, err := net.Listen("tcp", net.JoinHostPort(*host, strconv.Itoa(*port)))
	if err != nil {
		return err
	}
	address := listener.Addr().String()

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	server := &http.Server{
		Handler:           control.NewAPI(store, *token, logger).Routes(),
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       30 * time.Second,
		WriteTimeout:      30 * time.Second,
		IdleTimeout:       60 * time.Second,
		BaseContext:       func(net.Listener) context.Context { return ctx },
	}

	if *readyFile != "" {
		if err = os.WriteFile(*readyFile, []byte(address), 0o644); err != nil {
			return err
		}
	}
	fmt.Printf("trailrigd listening on %s\n", address)

	serveErr := make(chan error, 1)
	go func() { serveErr <- server.Serve(listener) }()

	select {
	case err = <-serveErr:
		if !errors.Is(err, http.ErrServerClosed) {
			return err
		}
		return nil
	case <-ctx.Done():
	}

	shutdown, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	logger.Info("shutting down control plane", "address", address)
	return server.Shutdown(shutdown)
}
