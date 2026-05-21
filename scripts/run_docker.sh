#!/bin/bash

export containerName=tfg_meccano_
export imageName=meccano-tfg:v1
export datasetsPath=/mnt/md1/datasets/VideoActions/meccano

if [ "$(docker ps -aq -f name=^/${containerName}$)" ]; then
    echo "Container $containerName already exists."
    currentImageId=$(docker inspect --format '{{.Image}}' $containerName 2>/dev/null)
    targetImageId=$(docker image inspect --format '{{.Id}}' $imageName 2>/dev/null)
    currentDatasetsSource=$(docker inspect --format '{{range .Mounts}}{{if eq .Destination "/datasets"}}{{.Source}}{{end}}{{end}}' $containerName 2>/dev/null)
    if { [ -n "$targetImageId" ] && [ "$currentImageId" != "$targetImageId" ]; } || \
       [ "$currentDatasetsSource" != "$datasetsPath" ]; then
        echo "Container image is outdated. Recreating..."
        docker stop $containerName >/dev/null 2>&1 || true
        docker rm $containerName >/dev/null 2>&1 || true
    fi
fi

if [ ! "$(docker ps -aq -f name=^/${containerName}$)" ]; then
    echo "Creating new container $containerName..."
    docker run -d --gpus '"device=0"' -it \
      --volume="/home/rboix/workspace/tfg-meccano:/workspace:rw" \
      --volume="$datasetsPath:/datasets:ro" \
      --workdir="/workspace" \
      --shm-size=16g \
      --memory=16g \
      --name $containerName \
      $imageName bash
    echo "Contenedor $containerName creado"
else
    if [ ! "$(docker ps -q -f name=^/${containerName}$)" ]; then
        echo "Starting container..."
        docker start $containerName
    else
        echo "Container is already running."
    fi
fi

echo "Para entrar ejecuta: docker attach $containerName"
