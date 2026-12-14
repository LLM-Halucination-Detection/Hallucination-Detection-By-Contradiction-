"""WS3 - MiniLM training configuration.
Owner: Abderrahmane Laariqbat
All hyperparameters live here, in one place.
"""

# The pretrained model we fine-tune (PRD: L12)
MODEL_NAME = "microsoft/MiniLM-L12-H384-uncased"

# Binary task: contradiction is the positive class
NUM_LABELS = 2
LABEL_MAPPING = {0: "non_contradiction", 1: "contradiction"}

# Training hyperparameters (PRD recommended starting values)
MAX_LENGTH = 256        # max tokens for context + response together
BATCH_SIZE = 16         # examples seen before each weight update
LEARNING_RATE = 2e-5    # small, to not destroy pretrained knowledge
EPOCHS = 5              # max passes over the training set
SEED = 42               # same seed as the data splits: reproducible