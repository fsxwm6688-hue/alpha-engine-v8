#!/bin/bash

set -e

echo "=========================================="
echo "   Alpha Engine V8 - Cloud Deployment"
echo "=========================================="

build() {
    echo "Building Docker image..."
    docker-compose build
    echo "Build completed successfully!"
}

run() {
    echo "Starting Alpha Engine..."
    docker-compose up -d
    echo "Alpha Engine started in background!"
    echo "Check logs with: docker-compose logs -f"
}

build_and_run() {
    build
    run
}

stop() {
    echo "Stopping Alpha Engine..."
    docker-compose down
    echo "Alpha Engine stopped!"
}

logs() {
    echo "Showing logs..."
    docker-compose logs -f
}

case "$1" in
    build)
        build
        ;;
    run)
        run
        ;;
    build-run)
        build_and_run
        ;;
    stop)
        stop
        ;;
    logs)
        logs
        ;;
    *)
        echo "Usage: $0 {build|run|build-run|stop|logs}"
        echo ""
        echo "Commands:"
        echo "  build        Build the Docker image"
        echo "  run          Start the container (requires built image)"
        echo "  build-run    Build image and start container"
        echo "  stop         Stop the container"
        echo "  logs         View container logs"
        exit 1
        ;;
esac