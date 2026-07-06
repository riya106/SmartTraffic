import cv2
import os

def extract_frames(video_path, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f'❌ Could not open: {video_path}')
        return 0

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        fps = 30
    count = 0
    saved = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Changed from fps*2 to fps*0.5 → more frames!
        if count % max(1, int(fps * 0.5)) == 0:
            path = f'{output_folder}/frame_{saved}.jpg'
            cv2.imwrite(path, frame)
            saved += 1
            print(f'✅ Saved frame {saved}')
        count += 1

    cap.release()
    print(f'🎉 Done! Frames: {saved}\n')
    return saved

videos = [
    'mumbai.mp4',
    'delhi.mp4',
    'kolkata.mp4',
    'video2.mp4',  # new 4 min video!
]
total = 0
for video in videos:
    print(f'\n📹 Processing: {video}')
    total += extract_frames(video, 'indian_frames')

print(f'\n✅ TOTAL FRAMES: {total}')