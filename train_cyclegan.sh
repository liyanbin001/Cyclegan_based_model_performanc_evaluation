#!/bin/bash

# ================= Configuration =================
# Set GPU ID
GPU_ID=0

# Set common training arguments (adjust as needed)
# n_epochs: Number of epochs with constant learning rate
# n_epochs_decay: Number of epochs to linearly decay learning rate to zero
# These settings mean each stage trains for 100 + 100 = 200 epochs
COMMON_ARGS="--gpu_ids ${GPU_ID} --n_epochs 100 --n_epochs_decay 100"

# Define list of dataset suffixes (ordered by training sequence)
# Corresponds to your datasets/HXQZM_0_0.1, HXQZM_0_0.3, etc.
STAGES=("0.15" "0.25" "0.35" "0.65" "0.75" "0.85")

# Define root Checkpoint directory (CycleGAN default is ./checkpoints)
CKPT_DIR="./checkpoints"

# ================= Script Logic =================

# Stop immediately if an error occurs
set -e

# Initialize the previous model name, used for the first iteration check
PREV_NAME=""

echo "=========================================="
echo "Starting CycleGAN Continuous Training Pipeline"
echo "=========================================="

for VAL in "${STAGES[@]}"; do
    # Construct current dataset path and experiment name
    DATAROOT="./datasets/HXQZM_0_${VAL}"
    CURR_NAME="HXQZM_0_${VAL}_cyclegan"

    echo "------------------------------------------"
    echo "Current Stage: ${VAL}"
    echo "Dataset: ${DATAROOT}"
    echo "Model Name: ${CURR_NAME}"

    # If this is not the first model, perform weight transfer
    if [ -n "$PREV_NAME" ]; then
        echo "Loading weights from previous stage (${PREV_NAME})..."

        # 1. Create checkpoint directory for the current model
        mkdir -p "${CKPT_DIR}/${CURR_NAME}"

        # 2. Copy the latest weight files from the previous stage to the current directory
        # Note: Usually we need both Generator (G) and Discriminator (D) weights.
        # Although you can copy only G if you just want to fine-tune the generator, copying all is recommended for stability.
        cp "${CKPT_DIR}/${PREV_NAME}/latest_net_"*.pth "${CKPT_DIR}/${CURR_NAME}/"

        echo "Weight copy completed. Preparing to start fine-tuning."

        # 3. Run training command
        # --continue_train: Tells the model to load existing weights from the directory
        # --epoch_count 1: Force reset the displayed epoch count to 1 (otherwise it continues from the previous model's epoch count)
        python3 train.py \
            --dataroot "${DATAROOT}" \
            --name "${CURR_NAME}" \
            --model cycle_gan \
            --epoch_count 1 \
            ${COMMON_ARGS}

    else
        # This is the first model in the list (0.1), train from scratch
        echo "This is the first stage. Starting training from scratch..."

        python3 train.py \
            --dataroot "${DATAROOT}" \
            --name "${CURR_NAME}" \
            --model cycle_gan \
            ${COMMON_ARGS}
    fi

    # Update PREV_NAME to use the current model as the baseline for the next iteration
    PREV_NAME="${CURR_NAME}"

    echo "Stage ${VAL} training completed!"
    echo ""
done

echo "=========================================="
echo "All stages completed successfully!"
echo "=========================================="