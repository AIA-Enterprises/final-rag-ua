#!/bin/bash
# Continuous hourly monitoring script for dataset generation

LOG_FILE="/tmp/generation_50k.log"
DATA_FILE="FINAL_DATASET/05_SYNTHETIC/synthetic_ukrainian_psychology.csv"
CHECKPOINT_FILE="FINAL_DATASET/05_SYNTHETIC/generation_checkpoint.json"
MONITOR_LOG="/tmp/hourly_progress.log"

while true; do
    TIMESTAMP=$(date "+%Y-%m-%d %H:%M:%S")

    echo "=======================================" | tee -a "$MONITOR_LOG"
    echo "📊 HOURLY PROGRESS REPORT - $TIMESTAMP" | tee -a "$MONITOR_LOG"
    echo "=======================================" | tee -a "$MONITOR_LOG"

    # Count actual examples
    if [ -f "$DATA_FILE" ]; then
        EXAMPLES=$(grep -c "^synthetic," "$DATA_FILE")
        PERCENTAGE=$(echo "scale=1; $EXAMPLES * 100 / 50000" | bc)
        FILE_SIZE=$(du -h "$DATA_FILE" | cut -f1)

        echo "✅ Examples: $EXAMPLES / 50,000 ($PERCENTAGE%)" | tee -a "$MONITOR_LOG"
        echo "📁 File Size: $FILE_SIZE" | tee -a "$MONITOR_LOG"

        # Checkpoint info
        if [ -f "$CHECKPOINT_FILE" ]; then
            echo "💾 Checkpoint: $(cat $CHECKPOINT_FILE | grep generated_count | cut -d':' -f2 | tr -d ' ,')" | tee -a "$MONITOR_LOG"
        fi
    else
        echo "⏳ File not created yet" | tee -a "$MONITOR_LOG"
    fi

    # Process status
    if ps aux | grep -q "[g]enerate_synthetic_ukrainian_data.py"; then
        PID=$(ps aux | grep "[g]enerate_synthetic_ukrainian_data.py" | awk '{print $2}')
        CPU=$(ps aux | grep "[g]enerate_synthetic_ukrainian_data.py" | awk '{print $3}')
        MEM=$(ps aux | grep "[g]enerate_synthetic_ukrainian_data.py" | awk '{print $4}')
        echo "🔄 Status: Running (PID: $PID, CPU: ${CPU}%, MEM: ${MEM}%)" | tee -a "$MONITOR_LOG"
    else
        echo "⚠️  Status: Process NOT running" | tee -a "$MONITOR_LOG"

        # Check if completed
        if [ -f "$DATA_FILE" ]; then
            FINAL_COUNT=$(grep -c "^synthetic," "$DATA_FILE")
            if [ "$FINAL_COUNT" -ge 50000 ]; then
                echo "🎉 COMPLETED! Generated $FINAL_COUNT examples" | tee -a "$MONITOR_LOG"
                exit 0
            else
                echo "❌ Process stopped early at $FINAL_COUNT examples" | tee -a "$MONITOR_LOG"
            fi
        fi
    fi

    # Recent activity
    echo -e "\n📝 Recent activity (last 5 lines):" | tee -a "$MONITOR_LOG"
    tail -5 "$LOG_FILE" | tee -a "$MONITOR_LOG"

    # Time estimate
    if [ -f "$DATA_FILE" ] && ps aux | grep -q "[g]enerate_synthetic_ukrainian_data.py"; then
        EXAMPLES=$(grep -c "^synthetic," "$DATA_FILE")
        if [ "$EXAMPLES" -gt 0 ]; then
            ELAPSED_HOURS=$(echo "scale=2; $(ps -o etimes= -p $(ps aux | grep "[g]enerate_synthetic_ukrainian_data.py" | awk '{print $2}')) / 3600" | bc)
            RATE=$(echo "scale=0; $EXAMPLES / $ELAPSED_HOURS" | bc)
            REMAINING=$(echo "scale=0; (50000 - $EXAMPLES) / $RATE" | bc)
            echo -e "\n⏱️  Rate: ~$RATE examples/hour" | tee -a "$MONITOR_LOG"
            echo "⏱️  Estimated completion: ~$REMAINING hours remaining" | tee -a "$MONITOR_LOG"
        fi
    fi

    echo -e "\n" | tee -a "$MONITOR_LOG"

    # Sleep for 1 hour (3600 seconds)
    sleep 3600
done
