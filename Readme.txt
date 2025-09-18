Card Classifier Neural Network with AutoML Pipeline
A comprehensive Streamlit application demo for training and deploying image classification models specifically designed for playing cards.
The application features automated hyperparameter optimization (AutoML), smart data augmentation, and multi-architecture support.

--Features--
AutoML Pipeline
    Automated Hyperparameter Optimization: Uses Optuna with 50+ trials to find optimal parameters
    Multi-Architecture Search: Tests EfficientNet-B0, ResNet-18, and MobileNet-V3 automatically
    Intelligent Pruning: Stops unpromising trials early to save computation time
    Smart Data Augmentation: Automatically enables augmentation for small datasets (<100 samples/class)
Manual Training Mode
    Full control over hyperparameters (learning rate, batch size, optimizer, architecture)
    Manual augmentation control
    Support for Adam, AdamW, and SGD optimizers
    Customizable training epochs and regularization parameters
Comprehensive Analysis
    Real-time training visualization
    Detailed hyperparameter optimization results
    Confusion matrices and classification reports
    Model performance metrics and comparisons
Prediction & Testing
    Single image prediction with confidence scores
    Batch testing on random images from test sets
    Visual prediction results with probability distributions

--Installation--
Prerequisites
    Python 3.8+
    CUDA-compatible GPU (optional but recommended)
Required Packages
    pip install streamlit torch torchvision timm matplotlib pandas numpy pillow requests scikit-learn seaborn optuna gdown
Full Installation
    # Clone or download the application
    # Install dependencies
    pip install -r requirements.txt

    # Run the application
    streamlit run app.py

--Dataset Structure--
Your dataset should follow this structure:

    dataset/
    ├── train/
    │   ├── class1/
    │   │   ├── image1.jpg
    │   │   └── image2.jpg
    │   └── class2/
    │       └── ...
    ├── valid/
    │   └── ... (same structure as train)
    └── test/
        └── ... (same structure as train)

--Usage--
Quick Start (Demo Mode)
    Select "Load Saved Model" in the sidebar
    Upload a previously trained .pth model file
    Navigate to "Single Image Prediction" tab
    Upload test images for instant predictions

--Training New Models--
AutoML Training (Recommended)
    Select "Train New Model" in sidebar
    Choose "AutoML Pipeline (Recommended)"
    Provide Google Drive dataset URL (zip file or folder)
    Set optimization trials (50-100 recommended)
    Click "Start AutoML Training Pipeline"
The AutoML pipeline will:
    Download and analyze your dataset
    Automatically optimize hyperparameters over 50+ trials
    Train the final model with best parameters
    Provide comprehensive optimization insights
Manual Training
    Select "Train New Model" and "Manual Training"
    Configure hyperparameters in sidebar:
        Number of epochs (1-50)
        Batch size (8, 16, 32, 64)
        Learning rate (1e-5 to 1e-2)
        Optimizer (Adam, AdamW, SGD)
        Model architecture (EfficientNet-B0, ResNet-18, ResNet-34, MobileNet-V3)
        Weight decay (1e-6 to 1e-2)
    Click "Start Manual Training"

--Model Architectures--
EfficientNet-B0
    Best for: General purpose, balanced performance
    Key features: Compound scaling, efficient parameter usage
    Use case: Default choice for most datasets
ResNet-18
    Best for: When you need interpretable features
    Key features: Residual connections, well-established architecture
    Use case: Baseline comparison, educational purposes
MobileNet-V3
    Best for: Mobile deployment, speed-critical applications
    Key features: Depthwise separable convolutions, optimized for mobile
    Use case: Edge deployment, resource-constrained environments


--Hyperparameter Optimization--
The AutoML pipeline optimizes:
    Learning Rate: Controls step size during training (1e-5 to 1e-2)
    Batch Size: Number of samples processed together (16, 32, 64)
    Optimizer: Algorithm for updating model weights (Adam, AdamW, SGD)
    Weight Decay: Regularization to prevent overfitting (1e-6 to 1e-2)
    Dropout: Randomly zeros neurons to reduce overfitting (0.1 to 0.5)

--Smart Data Augmentation--
Automatically applies when dataset has <100 samples per class:
    Random horizontal flips
    Random rotations (±15 degrees)
    Color jittering (brightness, contrast, saturation, hue)
    Random cropping with resize

--Application Tabs--
1. Model Training
    Configure and start training process
    Real-time progress monitoring
    Dataset analysis and validation
2. Download Model
    Save trained models with metadata
    Complete model packages include:
        Model weights and architecture
        Training history and metrics
        Class names and hyperparameters
        AutoML optimization results
3. Model Evaluation
    Test set accuracy calculation
    Detailed classification reports
    Confusion matrix visualization
4. Single Image Prediction
    Upload individual images for prediction
    Top-5 confidence scores
    Real-time inference
5. Test Image Predictions
    Batch prediction on random test images
    Visual results with true vs predicted labels
    Customizable number of test samples
6. Results Analysis
    Training history visualization
    Loss and accuracy curves
    Final model metrics
7. AutoML Insights
    Hyperparameter optimization results
    Trial progression analysis
    Parameter importance visualization
    Best trial comparisons

--Google Drive Integration--
Supported URL Formats
    Zip Files: https://drive.google.com/file/d/FILE_ID/view?usp=sharing
    Folders: https://drive.google.com/drive/folders/FOLDER_ID
Requirements
    Files/folders must be publicly accessible
    Zip files should contain train/valid/test folders
    Supported image formats: JPG, JPEG, PNG, BMP, TIFF

--Technical Specifications--
AutoML Configuration
    Optimization Trials: 20-100 (50 recommended)
    Epochs per Trial: 15 (for evaluation)
    Final Training Epochs: 25
    Pruning Strategy: Median pruner with 10 startup trials, 5 warmup steps
System Requirements
    Memory: 4GB+ RAM (8GB+ recommended)
    Storage: 2GB+ free space for datasets and models
    GPU: CUDA-compatible GPU recommended for faster training
    CPU: Multi-core processor recommended
Performance Benchmarks
    Small datasets (<1000 images): 10-30 minutes training
    Medium datasets (1000-10000 images): 30-120 minutes training
    Large datasets (>10000 images): 2+ hours training

--Troubleshooting--
Common Issues
    Dataset Download Fails
    Ensure Google Drive links are publicly accessible
    Check file/folder permissions
    Verify stable internet connection
    Install gdown: pip install gdown
CUDA Out of Memory
    Reduce batch size in manual training
    Close other GPU-intensive applications
    Use CPU training if GPU memory insufficient
Training Stops/Crashes
    Check available disk space
    Verify dataset structure
    Monitor system resources
    Check for corrupted images in dataset

--Error Messages--
"No test folder found"
    Ensure dataset contains train/valid/test folders
    Check folder naming (case-sensitive)
    Verify zip file extraction completed
"Model not found"
    Train a model first or load a saved model
    Check model file format (.pth)
    Verify model compatibility

--Best Practices--
Dataset Preparation
    Minimum samples per class: 20+ (50+ recommended)
    Image quality: High resolution, clear images
    Class balance: Similar number of samples per class
    Data quality: Remove corrupted or mislabeled images
Training Optimization
    AutoML trials: 50+ for thorough search
    Manual training: Start with default parameters
    Augmentation: Enable for small datasets
    Validation: Monitor overfitting
Model Deployment
    Save models after successful training
    Document hyperparameters and performance
    Test on representative images before deployment
    Consider model size for deployment constraints

File Structure
    enhanced_card_classifier/
    ├── app.py                 # Main Streamlit application
    ├── requirements.txt       # Python dependencies
    ├── README.md             # This file
    └── models/               # Saved model directory (created automatically)
        └── *.pth            # Saved model files

Possible areas for further extension:
    Additional model architectures
    Advanced augmentation techniques
    Distributed training support
    Mobile deployment optimization

--Key Modules--
PyTorch: Deep learning framework
Timm: Pre-trained models library
Optuna: Hyperparameter optimization
Streamlit: Web application framework
ImageNet: Pre-trained model weights
