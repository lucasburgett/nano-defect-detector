# Data Sources and Licenses

This document tracks all data sources used in this project.

## Mock Datasets (Development Only)

### NanoSEM (Synthetic)
- **Source**: Procedurally generated mock data
- **Type**: Synthetic SEM images with simulated defects
- **Count**: 35 images (20 OK, 15 defect)
- **Resolution**: 2048x2048 pixels
- **License**: Public domain (generated for this project)
- **Purpose**: Development and testing of the defect detection pipeline
- **Defect types**: Scratches, particles, cracks

### NanoParticleSEM (Synthetic)
- **Source**: Procedurally generated mock data
- **Type**: Synthetic SEM images with nanoparticles and defects
- **Count**: 35 images (20 OK, 15 defect)
- **Resolution**: 2048x2048 pixels
- **License**: Public domain (generated for this project)
- **Purpose**: Development and testing of the defect detection pipeline
- **Defect types**: Scratches, particles, cracks

## Notes

- All images include synthetic scale bars that are automatically cropped during preprocessing
- Defect masks are provided for supervised learning evaluation
- For production use, replace with real SEM/TEM datasets from appropriate sources
- When using real data, ensure proper licensing and attribution

## Real Data Sources (To Be Added)

When integrating real datasets, document here:
- Dataset name
- Source URL or DOI
- License type
- Citation requirements
- Number of images
- Image specifications
