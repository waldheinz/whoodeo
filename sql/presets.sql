-- Degradation presets: the whole recipe of each low clip.
-- {w2}/{h2} is half the master size; every -vf chain ends there.
-- {kbps:0.18} is a kbit/s bitrate from those pixels, the output frame rate and the given bits-per-pixel.
-- Apply: sqlite3 "$HOME/Library/Application Support/Whoodeo/whoodeo.sqlite" < sql/presets.sql
-- Existing clips stay valid when a recipe changes; to re-encode a preset, delete its rows and files.
BEGIN;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('mpeg4-rc04', 'mpeg4', '-vf "scale={w2}:{h2}:flags=bicubic" -c:v mpeg4 -b:v {kbps:0.18}k -bf 2 -b_qfactor 1.5 -b_qoffset 1 -i_qfactor 0.8 -qmin 2 -qmax 31 -lumi_mask 0.08 -dark_mask 0.05 -mpv_flags +naq+qp_rd -mbd rd -pix_fmt yuv420p', 1, 1, 'MPEG-4 Ratecontrol, volle Bildrate, Ziel 0,18 Bit/Pixel (etwa wie das frühere q4)', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('mpeg4-rc06', 'mpeg4', '-vf "scale={w2}:{h2}:flags=bicubic" -c:v mpeg4 -b:v {kbps:0.10}k -bf 2 -b_qfactor 1.5 -b_qoffset 1 -i_qfactor 0.8 -qmin 2 -qmax 31 -lumi_mask 0.08 -dark_mask 0.05 -mpv_flags +naq+qp_rd -mbd rd -pix_fmt yuv420p', 1, 1, 'MPEG-4 Ratecontrol, volle Bildrate, Ziel 0,10 Bit/Pixel (etwa wie das frühere q6)', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('x264-crf18', 'h264', '-vf "scale={w2}:{h2}:flags=bicubic" -c:v libx264 -crf 18 -preset medium -pix_fmt yuv420p', 1, 1, 'H.264 CRF 18, volle Bildrate', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('x264-crf20', 'h264', '-vf "scale={w2}:{h2}:flags=bicubic" -c:v libx264 -crf 20 -preset medium -pix_fmt yuv420p', 1, 1, 'H.264 CRF 20, volle Bildrate', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('x264-crf22', 'h264', '-vf "scale={w2}:{h2}:flags=bicubic" -c:v libx264 -crf 22 -preset medium -pix_fmt yuv420p', 1, 1, 'H.264 CRF 22, volle Bildrate', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('x264-crf24', 'h264', '-vf "scale={w2}:{h2}:flags=bicubic" -c:v libx264 -crf 24 -preset medium -pix_fmt yuv420p', 1, 1, 'H.264 CRF 24, volle Bildrate', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('blend-mpeg4-rc04', 'mpeg4', '-vf "scale={w2}:{h2}:flags=bicubic,tmix=frames=2:weights=''1 1'',select=''eq(mod(n\,2)\,1)''" -c:v mpeg4 -b:v {kbps:0.18}k -bf 2 -b_qfactor 1.5 -b_qoffset 1 -i_qfactor 0.8 -qmin 2 -qmax 31 -lumi_mask 0.08 -dark_mask 0.05 -mpv_flags +naq+qp_rd -mbd rd -pix_fmt yuv420p', 2, 1, '50i->25p Blend: Nachbarbilder 1:1 gemischt, halbe Bildrate, MPEG-4 Ratecontrol 0,18 Bit/Pixel', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('blend-mpeg4-rc06', 'mpeg4', '-vf "scale={w2}:{h2}:flags=bicubic,tmix=frames=2:weights=''1 1'',select=''eq(mod(n\,2)\,1)''" -c:v mpeg4 -b:v {kbps:0.10}k -bf 2 -b_qfactor 1.5 -b_qoffset 1 -i_qfactor 0.8 -qmin 2 -qmax 31 -lumi_mask 0.08 -dark_mask 0.05 -mpv_flags +naq+qp_rd -mbd rd -pix_fmt yuv420p', 2, 1, '50i->25p Blend: Nachbarbilder 1:1 gemischt, halbe Bildrate, MPEG-4 Ratecontrol 0,10 Bit/Pixel', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('blend-x264-crf18', 'h264', '-vf "scale={w2}:{h2}:flags=bicubic,tmix=frames=2:weights=''1 1'',select=''eq(mod(n\,2)\,1)''" -c:v libx264 -crf 18 -preset medium -pix_fmt yuv420p', 2, 1, '50i->25p Blend: Nachbarbilder 1:1 gemischt, halbe Bildrate, H.264 CRF 18', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('blend-x264-crf22', 'h264', '-vf "scale={w2}:{h2}:flags=bicubic,tmix=frames=2:weights=''1 1'',select=''eq(mod(n\,2)\,1)''" -c:v libx264 -crf 22 -preset medium -pix_fmt yuv420p', 2, 1, '50i->25p Blend: Nachbarbilder 1:1 gemischt, halbe Bildrate, H.264 CRF 22', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('blend-x264-crf26', 'h264', '-vf "scale={w2}:{h2}:flags=bicubic,tmix=frames=2:weights=''1 1'',select=''eq(mod(n\,2)\,1)''" -c:v libx264 -crf 26 -preset medium -pix_fmt yuv420p', 2, 1, '50i->25p Blend: Nachbarbilder 1:1 gemischt, halbe Bildrate, H.264 CRF 26', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('yadif-mpeg4-rc04', 'mpeg4', '-vf "scale={w2}:{h2}:flags=bicubic,tinterlace=mode=interleave_top,setfield=tff,yadif=mode=0:parity=tff" -c:v mpeg4 -b:v {kbps:0.18}k -bf 2 -b_qfactor 1.5 -b_qoffset 1 -i_qfactor 0.8 -qmin 2 -qmax 31 -lumi_mask 0.08 -dark_mask 0.05 -mpv_flags +naq+qp_rd -mbd rd -pix_fmt yuv420p', 2, 1, '50i->25p gewebt, yadif deinterlaced, halbe Bildrate, MPEG-4 Ratecontrol 0,18 Bit/Pixel', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('yadif-mpeg4-rc06', 'mpeg4', '-vf "scale={w2}:{h2}:flags=bicubic,tinterlace=mode=interleave_top,setfield=tff,yadif=mode=0:parity=tff" -c:v mpeg4 -b:v {kbps:0.10}k -bf 2 -b_qfactor 1.5 -b_qoffset 1 -i_qfactor 0.8 -qmin 2 -qmax 31 -lumi_mask 0.08 -dark_mask 0.05 -mpv_flags +naq+qp_rd -mbd rd -pix_fmt yuv420p', 2, 1, '50i->25p gewebt, yadif deinterlaced, halbe Bildrate, MPEG-4 Ratecontrol 0,10 Bit/Pixel', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('yadif-x264-crf18', 'h264', '-vf "scale={w2}:{h2}:flags=bicubic,tinterlace=mode=interleave_top,setfield=tff,yadif=mode=0:parity=tff" -c:v libx264 -crf 18 -preset medium -pix_fmt yuv420p', 2, 1, '50i->25p gewebt, yadif deinterlaced, halbe Bildrate, H.264 CRF 18', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('yadif-x264-crf22', 'h264', '-vf "scale={w2}:{h2}:flags=bicubic,tinterlace=mode=interleave_top,setfield=tff,yadif=mode=0:parity=tff" -c:v libx264 -crf 22 -preset medium -pix_fmt yuv420p', 2, 1, '50i->25p gewebt, yadif deinterlaced, halbe Bildrate, H.264 CRF 22', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('yadif-x264-crf26', 'h264', '-vf "scale={w2}:{h2}:flags=bicubic,tinterlace=mode=interleave_top,setfield=tff,yadif=mode=0:parity=tff" -c:v libx264 -crf 26 -preset medium -pix_fmt yuv420p', 2, 1, '50i->25p gewebt, yadif deinterlaced, halbe Bildrate, H.264 CRF 26', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('comb-mpeg4-rc04', 'mpeg4', '-vf "scale={w2}:{h2}:flags=bicubic,tinterlace=mode=interleave_top,format=yuv444p,convolution=0 0 0 0 72 0 0 28 0:0 0 0 0 72 0 0 28 0:0 0 0 0 72 0 0 28 0:0 0 0 0 1 0 0 0 0:0.01:0.01:0.01:1,setfield=prog" -c:v mpeg4 -b:v {kbps:0.18}k -bf 2 -b_qfactor 1.5 -b_qoffset 1 -i_qfactor 0.8 -qmin 2 -qmax 31 -lumi_mask 0.08 -dark_mask 0.05 -mpv_flags +naq+qp_rd -mbd rd -pix_fmt yuv420p', 2, 1, '50i->25p gewebt, Restkamm (28 % Nachbarzeile), halbe Bildrate, MPEG-4 Ratecontrol 0,18 Bit/Pixel', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('comb-mpeg4-rc06', 'mpeg4', '-vf "scale={w2}:{h2}:flags=bicubic,tinterlace=mode=interleave_top,format=yuv444p,convolution=0 0 0 0 72 0 0 28 0:0 0 0 0 72 0 0 28 0:0 0 0 0 72 0 0 28 0:0 0 0 0 1 0 0 0 0:0.01:0.01:0.01:1,setfield=prog" -c:v mpeg4 -b:v {kbps:0.10}k -bf 2 -b_qfactor 1.5 -b_qoffset 1 -i_qfactor 0.8 -qmin 2 -qmax 31 -lumi_mask 0.08 -dark_mask 0.05 -mpv_flags +naq+qp_rd -mbd rd -pix_fmt yuv420p', 2, 1, '50i->25p gewebt, Restkamm (28 % Nachbarzeile), halbe Bildrate, MPEG-4 Ratecontrol 0,10 Bit/Pixel', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('comb-x264-crf18', 'h264', '-vf "scale={w2}:{h2}:flags=bicubic,tinterlace=mode=interleave_top,format=yuv444p,convolution=0 0 0 0 72 0 0 28 0:0 0 0 0 72 0 0 28 0:0 0 0 0 72 0 0 28 0:0 0 0 0 1 0 0 0 0:0.01:0.01:0.01:1,setfield=prog" -c:v libx264 -crf 18 -preset medium -pix_fmt yuv420p', 2, 1, '50i->25p gewebt, Restkamm (28 % Nachbarzeile), halbe Bildrate, H.264 CRF 18', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('comb-x264-crf22', 'h264', '-vf "scale={w2}:{h2}:flags=bicubic,tinterlace=mode=interleave_top,format=yuv444p,convolution=0 0 0 0 72 0 0 28 0:0 0 0 0 72 0 0 28 0:0 0 0 0 72 0 0 28 0:0 0 0 0 1 0 0 0 0:0.01:0.01:0.01:1,setfield=prog" -c:v libx264 -crf 22 -preset medium -pix_fmt yuv420p', 2, 1, '50i->25p gewebt, Restkamm (28 % Nachbarzeile), halbe Bildrate, H.264 CRF 22', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('comb-x264-crf26', 'h264', '-vf "scale={w2}:{h2}:flags=bicubic,tinterlace=mode=interleave_top,format=yuv444p,convolution=0 0 0 0 72 0 0 28 0:0 0 0 0 72 0 0 28 0:0 0 0 0 72 0 0 28 0:0 0 0 0 1 0 0 0 0:0.01:0.01:0.01:1,setfield=prog" -c:v libx264 -crf 26 -preset medium -pix_fmt yuv420p', 2, 1, '50i->25p gewebt, Restkamm (28 % Nachbarzeile), halbe Bildrate, H.264 CRF 26', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('krumm-comb-pal-x264-crf16', 'h264', '-vf "scale=trunc(iw*3/10)*2:trunc(ih*3/10)*2:flags=bicubic,tinterlace=mode=interleave_top,scale={w2}:{h2}:flags=bilinear,setfield=prog" -c:v libx264 -crf 16 -preset slow -pix_fmt yuv420p', 2, 1, 'gewebt auf 1.2x Low-Groesse (PAL 576->480), bilinear krumm skaliert, Kamm bleibt, halbe Bildrate, H.264 CRF 16 slow', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('krumm-comb-pal-x264-crf20', 'h264', '-vf "scale=trunc(iw*3/10)*2:trunc(ih*3/10)*2:flags=bicubic,tinterlace=mode=interleave_top,scale={w2}:{h2}:flags=bilinear,setfield=prog" -c:v libx264 -crf 20 -preset slow -pix_fmt yuv420p', 2, 1, 'gewebt auf 1.2x Low-Groesse (PAL 576->480), bilinear krumm skaliert, Kamm bleibt, halbe Bildrate, H.264 CRF 20 slow', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('krumm-comb-pal-x264-crf24', 'h264', '-vf "scale=trunc(iw*3/10)*2:trunc(ih*3/10)*2:flags=bicubic,tinterlace=mode=interleave_top,scale={w2}:{h2}:flags=bilinear,setfield=prog" -c:v libx264 -crf 24 -preset slow -pix_fmt yuv420p', 2, 1, 'gewebt auf 1.2x Low-Groesse (PAL 576->480), bilinear krumm skaliert, Kamm bleibt, halbe Bildrate, H.264 CRF 24 slow', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('blend-pal30-x264-crf16', 'h264', '-vf "scale=trunc(iw*9/32)*2:trunc(ih*3/10)*2:flags=bicubic,select=''not(eq(mod(n\,12)\,4)+eq(mod(n\,12)\,9))'',tinterlace=mode=interleave_top,setfield=prog,convolution=0 1 0 0 2 0 0 1 0:0 1 0 0 2 0 0 1 0:0 1 0 0 2 0 0 1 0,setpts=N/25/TB,fps=300,tmix=frames=12,select=''not(mod(n\,10))'',scale={w2}:{h2}:flags=bilinear,trim=end_frame={low_frames}" -c:v libx264 -preset medium -profile:v main -crf 16 -x264-params ref=2:bframes=2:keyint=30:min-keyint=16:scenecut=0 -pix_fmt yuv420p', 2, 1, 'PAL 576i Linear-Blend-Deinterlace, 25p zu 30p linear gemischt (Phase 1/12), bilinear auf Low-Groesse, halbe Bildrate, H.264 CRF 16 medium ref=2 bf=2', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('blend-pal30-x264-crf19', 'h264', '-vf "scale=trunc(iw*9/32)*2:trunc(ih*3/10)*2:flags=bicubic,select=''not(eq(mod(n\,12)\,4)+eq(mod(n\,12)\,9))'',tinterlace=mode=interleave_top,setfield=prog,convolution=0 1 0 0 2 0 0 1 0:0 1 0 0 2 0 0 1 0:0 1 0 0 2 0 0 1 0,setpts=N/25/TB,fps=300,tmix=frames=12,select=''not(mod(n\,10))'',scale={w2}:{h2}:flags=bilinear,trim=end_frame={low_frames}" -c:v libx264 -preset medium -profile:v main -crf 19 -x264-params ref=2:bframes=2:keyint=30:min-keyint=16:scenecut=0 -pix_fmt yuv420p', 2, 1, 'PAL 576i Linear-Blend-Deinterlace, 25p zu 30p linear gemischt (Phase 1/12), bilinear auf Low-Groesse, halbe Bildrate, H.264 CRF 19 medium ref=2 bf=2', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('blend-pal30-x264-crf22', 'h264', '-vf "scale=trunc(iw*9/32)*2:trunc(ih*3/10)*2:flags=bicubic,select=''not(eq(mod(n\,12)\,4)+eq(mod(n\,12)\,9))'',tinterlace=mode=interleave_top,setfield=prog,convolution=0 1 0 0 2 0 0 1 0:0 1 0 0 2 0 0 1 0:0 1 0 0 2 0 0 1 0,setpts=N/25/TB,fps=300,tmix=frames=12,select=''not(mod(n\,10))'',scale={w2}:{h2}:flags=bilinear,trim=end_frame={low_frames}" -c:v libx264 -preset medium -profile:v main -crf 22 -x264-params ref=2:bframes=2:keyint=30:min-keyint=16:scenecut=0 -pix_fmt yuv420p', 2, 1, 'PAL 576i Linear-Blend-Deinterlace, 25p zu 30p linear gemischt (Phase 1/12), bilinear auf Low-Groesse, halbe Bildrate, H.264 CRF 22 medium ref=2 bf=2', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('blend-pal30-mpeg4-rc04', 'mpeg4', '-vf "scale=trunc(iw*9/32)*2:trunc(ih*3/10)*2:flags=bicubic,select=''not(eq(mod(n\,12)\,4)+eq(mod(n\,12)\,9))'',tinterlace=mode=interleave_top,setfield=prog,convolution=0 1 0 0 2 0 0 1 0:0 1 0 0 2 0 0 1 0:0 1 0 0 2 0 0 1 0,setpts=N/25/TB,fps=300,tmix=frames=12,select=''not(mod(n\,10))'',scale={w2}:{h2}:flags=bilinear,trim=end_frame={low_frames}" -c:v mpeg4 -b:v {kbps:0.18}k -bf 2 -b_qfactor 1.5 -b_qoffset 1 -i_qfactor 0.8 -qmin 2 -qmax 31 -lumi_mask 0.08 -dark_mask 0.05 -mpv_flags +naq+qp_rd -mbd rd -pix_fmt yuv420p', 2, 1, 'PAL 576i Linear-Blend-Deinterlace, 25p zu 30p linear gemischt (Phase 1/12), bilinear auf Low-Groesse, halbe Bildrate, MPEG-4 Ratecontrol 0,18 Bit/Pixel', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('blend-pal30-mpeg4-rc06', 'mpeg4', '-vf "scale=trunc(iw*9/32)*2:trunc(ih*3/10)*2:flags=bicubic,select=''not(eq(mod(n\,12)\,4)+eq(mod(n\,12)\,9))'',tinterlace=mode=interleave_top,setfield=prog,convolution=0 1 0 0 2 0 0 1 0:0 1 0 0 2 0 0 1 0:0 1 0 0 2 0 0 1 0,setpts=N/25/TB,fps=300,tmix=frames=12,select=''not(mod(n\,10))'',scale={w2}:{h2}:flags=bilinear,trim=end_frame={low_frames}" -c:v mpeg4 -b:v {kbps:0.10}k -bf 2 -b_qfactor 1.5 -b_qoffset 1 -i_qfactor 0.8 -qmin 2 -qmax 31 -lumi_mask 0.08 -dark_mask 0.05 -mpv_flags +naq+qp_rd -mbd rd -pix_fmt yuv420p', 2, 1, 'PAL 576i Linear-Blend-Deinterlace, 25p zu 30p linear gemischt (Phase 1/12), bilinear auf Low-Groesse, halbe Bildrate, MPEG-4 Ratecontrol 0,10 Bit/Pixel', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
COMMIT;
