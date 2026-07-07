import sys
# Force UTF-8 encoding for standard streams to prevent UnicodeEncodeError on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

import os
import argparse
from pathlib import Path
import json
import torch

from src.data_loader import get_dataloaders
from src.train import train_model
from src.explain import generate_and_save_gradcam
from src.optimize import export_pytorch_to_onnx, convert_onnx_to_tensorrt
from src.benchmark import run_benchmarks
from src.report_generator import generate_pdf_report
from src.database import init_db, add_patient, add_scan

def main():
    parser = argparse.ArgumentParser(description="Tuberculosis Medical AI Diagnostic Pipeline")
    parser.add_argument("--model", type=str, default="mobilenet_v3", choices=["mobilenet_v3", "efficientnet_b0"],
                        help="Model architecture (default: mobilenet_v3)")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs (default: 15)")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate (default: 0.0001)")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory for data storage")
    parser.add_argument("--save-dir", type=str, default="models", help="Directory to save models and plots")
    args = parser.parse_args()

    print("\n" + "="*50)
    print("      TUBERCULOSIS AI/ML PIPELINE ORCHESTRATOR      ")
    print("="*50 + "\n")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device detected: {device}")
    
    # Step 1: Initialize DB
    print("\n--- STEP 1: INITIALIZING DATABASE ---")
    init_db()
    
    # Step 2: Download, preprocess, train and evaluate model
    print("\n--- STEP 2: TRAINING MODEL AND SAVING EVALUATION PLOTS ---")
    metrics = train_model(
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        data_dir=args.data_dir,
        save_dir=args.save_dir,
        device=device
    )
    
    model_weight_path = Path(args.save_dir) / f"best_tb_model_{args.model}.pth"
    
    # Step 3: Export to ONNX
    print("\n--- STEP 3: EXPORTING MODEL TO ONNX ---")
    onnx_path = Path(args.save_dir) / f"best_tb_model_{args.model}.onnx"
    export_pytorch_to_onnx(
        model_path=model_weight_path,
        model_name=args.model,
        onnx_save_path=onnx_path,
        device="cpu"  # Export on CPU for cross-platform stability
    )
    
    # Step 4: Generate Grad-CAM Explainable AI Visualizations
    print("\n--- STEP 4: GENERATING EXPLAINABLE AI HEATMAPS ---")
    # Load best model for Grad-CAM
    from src.model import get_tuberculosis_model
    model = get_tuberculosis_model(args.model, pretrained=False)
    model.load_state_dict(torch.load(model_weight_path, map_location=device))
    model = model.to(device)
    model.eval()
    
    # Run loaders to get test data paths
    _, _, test_loader, _, _, test_data = get_dataloaders(args.data_dir, args.batch_size)
    
    # Generate Grad-CAM for a few sample images (one TB positive if available, one Normal)
    temp_dir = Path("data/temp")
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    samples_generated = 0
    tb_sample_path = None
    normal_sample_path = None
    
    tb_cam_path = None
    normal_cam_path = None
    
    for img_path, label in test_data:
        path_obj = Path(img_path)
        if label == 1 and tb_sample_path is None:
            tb_sample_path = path_obj
            tb_cam_path = temp_dir / f"gradcam_sample_tb.png"
            generate_and_save_gradcam(model, args.model, tb_sample_path, tb_cam_path, device)
            samples_generated += 1
        elif label == 0 and normal_sample_path is None:
            normal_sample_path = path_obj
            normal_cam_path = temp_dir / f"gradcam_sample_normal.png"
            generate_and_save_gradcam(model, args.model, normal_sample_path, normal_cam_path, device)
            samples_generated += 1
        if samples_generated >= 2:
            break
            
    # Step 5: Test Report PDF Generation
    print("\n--- STEP 5: COMPILING TEST MEDICAL REPORT PDF ---")
    p_info = {"patient_id": "P-TEST-99", "name": "Alexander Fleming", "age": 55, "gender": "Male"}
    
    # Generate mock report for TB sample
    if tb_sample_path and tb_cam_path:
        s_info = {
            "scan_date": "2026-06-05 14:15:00",
            "image_path": str(tb_sample_path),
            "prediction_score": 0.942,
            "prediction_label": "Tuberculosis",
            "gradcam_path": str(tb_cam_path),
            "doctor_notes": "Significant infiltrate observed in upper lung zones. Grad-CAM confirms AI focus matches clinical lesion areas. GeneXpert test requested."
        }
        report_pdf_path = Path(args.data_dir) / "reports" / "test_tb_report.pdf"
        generate_pdf_report(p_info, s_info, report_pdf_path)
        
        # Log to database for verification
        add_patient(p_info['patient_id'], p_info['name'], p_info['age'], p_info['gender'])
        add_scan(p_info['patient_id'], s_info['image_path'], s_info['prediction_score'], 
                 s_info['prediction_label'], s_info['gradcam_path'], s_info['doctor_notes'])
        
    # Step 6: Run Latency Benchmarks
    print("\n--- STEP 6: RUNNING SYSTEM INFERENCE BENCHMARKS ---")
    run_benchmarks(
        pytorch_model=model,
        model_name=args.model,
        onnx_path=onnx_path
    )
    
    # Step 7: TensorRT Conversion info
    print("\n--- STEP 7: TENSORRT ENGINE COMPILATION CHECK ---")
    engine_path = Path(args.save_dir) / f"best_tb_model_{args.model}.engine"
    convert_onnx_to_tensorrt(onnx_path, engine_path, fp16=True)
    
    print("\n" + "="*50)
    print("      PIPELINE COMPLETED SUCCESSFULLY!      ")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()
