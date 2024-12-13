#!/bin/bash

# Text colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}Starting cleanup process...${NC}"

# Function to print section headers
print_section() {
    echo -e "\n${YELLOW}=== $1 ===${NC}"
}

# Function to check command status
check_status() {
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✓ $1 completed successfully${NC}"
    else
        echo -e "${RED}✗ $1 failed${NC}"
    fi
}

# Python cleanup
print_section "Cleaning Python cache files"
find . -type d -name "__pycache__" -exec rm -r {} + 2>/dev/null
find . -type f -name "*.pyc" -delete
find . -type f -name "*.pyo" -delete
find . -type f -name "*.pyd" -delete
check_status "Python cleanup"

# Remove test cache
print_section "Cleaning test cache"
rm -rf .pytest_cache
rm -rf .coverage
rm -rf htmlcov
check_status "Test cache cleanup"

# Clean JavaScript builds
print_section "Cleaning JavaScript builds"
rm -rf traffic_sim/web/static/bundle.js*
rm -rf node_modules
check_status "JavaScript cleanup"

# Clean temporary and generated files
print_section "Cleaning temporary files"
rm -rf build/
rm -rf dist/
rm -rf *.egg-info/
rm -rf .eggs/
rm -rf .tox/
check_status "Temporary files cleanup"

# Clean visualization outputs
print_section "Cleaning visualization outputs"
rm -rf visualization_output/*
rm -rf simulation_data/*
check_status "Visualization cleanup"

# Git maintenance
print_section "Performing Git maintenance"

# Check if in git repository
if git rev-parse --git-dir > /dev/null 2>&1; then
    # Remove untracked files from Git
    echo "Cleaning untracked files..."
    git clean -n
    echo -e "${YELLOW}Above files will be removed. Continue? (y/n)${NC}"
    read -r response
    if [[ "$response" =~ ^[Yy]$ ]]; then
        git clean -fd
        check_status "Git clean"
    fi

    # Prune remote branches
    echo "Pruning remote branches..."
    git fetch --prune
    check_status "Git prune"

    # Remove merged branches
    echo "Removing merged branches..."
    git branch --merged | grep -v "\*" | grep -v "main" | grep -v "master" | xargs -n 1 git branch -d
    check_status "Branch cleanup"

    # Garbage collection
    echo "Running garbage collection..."
    git gc --aggressive --prune=now
    check_status "Git garbage collection"

    # Verify repository
    echo "Verifying repository..."
    git fsck --full
    check_status "Repository verification"
else
    echo -e "${RED}Not a git repository${NC}"
fi

# Clean environment
print_section "Cleaning virtual environment"
echo -e "${YELLOW}Do you want to clean the virtual environment? (y/n)${NC}"
read -r response
if [[ "$response" =~ ^[Yy]$ ]]; then
    rm -rf venv
    rm -rf env
    python -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    check_status "Virtual environment cleanup"
fi

print_section "Cleanup Summary"
echo -e "${GREEN}Cleanup process completed!${NC}"
echo -e "${YELLOW}Don't forget to:${NC}"
echo "1. Review any error messages above"
echo "2. Run tests to ensure everything works"
echo "3. Commit any important changes"

# Make the script executable
chmod +x cleanup.sh 