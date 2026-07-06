from collections import Counter
import csv
from datetime import datetime
from yt_dlp import YoutubeDL

# base_url = "https://www.youtube.com/@HTVTinT%E1%BB%A9c"
# base_url = "https://www.youtube.com/@vtv24"
base_url = "https://www.youtube.com/@PTTTHBacNinh"
ydl_opts = { "extract_flat": True, "skip_download": True, "playlistend": 100000, "quiet": True, }

channel_name = ""
videos_list = []
date_counter = Counter()

with YoutubeDL(ydl_opts) as ydl:
    print("Đang quét dữ liệu từ kênh Youtube...")
    video_tab_info = ydl.extract_info(f"{base_url}/videos", download=False)
    channel_name = video_tab_info.get("uploader") 
    if "entries" in video_tab_info:
        for entry in video_tab_info["entries"]:
            if not entry:
                continue

            duration = entry.get("duration")
            if duration and duration > 600:
                # Xử lý ngày đăng
                raw_date = entry.get("upload_date")
                formatted_date = ""
                if raw_date:
                    try:
                        formatted_date = datetime.strptime( raw_date, "%Y%m%d" ).strftime("%d/%m/%Y")
                    except Exception:
                        formatted_date = raw_date

                # Đếm số lượng theo ngày
                date_counter[formatted_date] += 1

                # Lấy link video
                url = entry.get( "url" ) or f"https://www.youtube.com/watch?v={entry.get('id')}"
                videos_list.append( { "title": entry.get("title"), "url": url, "duration": duration, } )

            if len(videos_list) == 100000:
                print("-> Đã thu thập đủ 100 video dài > 600s!")
                break

def format_duration(sec):
    if sec is None:
        return ""
    m, s = divmod(int(sec), 60)
    return f"{m}:{s:02d}"

output_file = f"{channel_name}_chi_tiet_video.csv"
headers = ["link_videos", "title_videos", "duration_videos",]

with open(output_file, mode="w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(headers)
    for v in videos_list:
        row = [v["url"], v["title"], format_duration(v["duration"])]
        writer.writerow(row)

print("---")
print(f"Hoàn thành!")
print(f"- Chi tiết 100 video lưu tại: {output_file}")



