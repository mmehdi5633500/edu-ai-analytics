import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from src.data_generator import StudentDataGenerator
from src.data_processor  import DataProcessor
from src.analyzer        import StudentAnalyzer
from src.visualizer      import StudentVisualizer
from src.ml_predictor    import StudentMLPredictor

print("\n" + "🎓 " * 15)
print("   EDUAI ANALYTICS PLATFORM")
print("🎓 " * 15)

# Generate
generator = StudentDataGenerator()
df_raw    = generator.generate()
generator.save(df_raw)

# Process
processor = DataProcessor()
df_clean  = processor.run()

# Analyze
analyzer = StudentAnalyzer(df_clean)
analyzer.run_all()

# Visualize
visualizer = StudentVisualizer(df_clean)
visualizer.run_all()

# ML
predictor = StudentMLPredictor(df_clean)
predictor.run_all()

print("\n" + "="*50)
print("   PLATFORM COMPLETE ✅")
print("="*50)