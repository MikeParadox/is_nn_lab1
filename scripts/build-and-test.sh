#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
dotnet restore NeuralShapes.sln
dotnet build NeuralShapes.sln --configuration Release --no-restore
dotnet test NeuralShapes.sln --configuration Release --no-build
