#!/bin/bash
# Start automated stock training in background

echo "🤖 Starting Automated Stock Trainer in background..."
echo "📝 Logs will be saved to auto_training_logs/"
echo "💾 Models will be saved to auto_models/"
echo "🛑 To stop: pkill -f auto_stock_trainer.py"

# Run in background with nohup
nohup python3 auto_stock_trainer.py > auto_training.log 2>&1 &

echo "✅ Background training started with PID: $!"
echo "📋 Check progress: tail -f auto_training.log"
echo "📊 Check status: ps aux | grep auto_stock_trainer.py"