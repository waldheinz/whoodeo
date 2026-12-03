-- Degradation presets: the whole recipe of each low clip.
-- {w2}/{h2} is half the master size; every -vf chain ends there.
-- Apply: sqlite3 "$HOME/Library/Application Support/Whoodeo/whoodeo.sqlite" < sql/presets.sql
-- Existing clips stay valid when a recipe changes; to re-encode a preset, delete its rows and files.
BEGIN;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('mpeg4-q04', 'mpeg4', '-vf "scale={w2}:{h2}:flags=bicubic" -c:v mpeg4 -q:v 4 -bf 2 -b_qfactor 1.5 -b_qoffset 1 -pix_fmt yuv420p', 1, 1, 'MPEG-4 q4, volle Bildrate', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('mpeg4-q06', 'mpeg4', '-vf "scale={w2}:{h2}:flags=bicubic" -c:v mpeg4 -q:v 6 -bf 2 -b_qfactor 1.5 -b_qoffset 1 -pix_fmt yuv420p', 1, 1, 'MPEG-4 q6, volle Bildrate', 1)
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
VALUES('blend-mpeg4-q04', 'mpeg4', '-vf "scale={w2}:{h2}:flags=bicubic,tmix=frames=2:weights=''1 1'',select=''eq(mod(n\,2)\,1)''" -c:v mpeg4 -q:v 4 -bf 2 -b_qfactor 1.5 -b_qoffset 1 -pix_fmt yuv420p', 2, 1, '50i->25p Blend: Nachbarbilder 1:1 gemischt, halbe Bildrate, MPEG-4 q4', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('blend-mpeg4-q05', 'mpeg4', '-vf "scale={w2}:{h2}:flags=bicubic,tmix=frames=2:weights=''1 1'',select=''eq(mod(n\,2)\,1)''" -c:v mpeg4 -q:v 5 -bf 2 -b_qfactor 1.5 -b_qoffset 1 -pix_fmt yuv420p', 2, 1, '50i->25p Blend: Nachbarbilder 1:1 gemischt, halbe Bildrate, MPEG-4 q5', 1)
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
VALUES('yadif-mpeg4-q04', 'mpeg4', '-vf "scale={w2}:{h2}:flags=bicubic,tinterlace=mode=interleave_top,setfield=tff,yadif=mode=0:parity=tff" -c:v mpeg4 -q:v 4 -bf 2 -b_qfactor 1.5 -b_qoffset 1 -pix_fmt yuv420p', 2, 1, '50i->25p gewebt, yadif deinterlaced, halbe Bildrate, MPEG-4 q4', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('yadif-mpeg4-q05', 'mpeg4', '-vf "scale={w2}:{h2}:flags=bicubic,tinterlace=mode=interleave_top,setfield=tff,yadif=mode=0:parity=tff" -c:v mpeg4 -q:v 5 -bf 2 -b_qfactor 1.5 -b_qoffset 1 -pix_fmt yuv420p', 2, 1, '50i->25p gewebt, yadif deinterlaced, halbe Bildrate, MPEG-4 q5', 1)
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
VALUES('comb-mpeg4-q04', 'mpeg4', '-vf "scale={w2}:{h2}:flags=bicubic,tinterlace=mode=interleave_top,format=yuv444p,convolution=0 0 0 0 72 0 0 28 0:0 0 0 0 72 0 0 28 0:0 0 0 0 72 0 0 28 0:0 0 0 0 1 0 0 0 0:0.01:0.01:0.01:1,setfield=prog" -c:v mpeg4 -q:v 4 -bf 2 -b_qfactor 1.5 -b_qoffset 1 -pix_fmt yuv420p', 2, 1, '50i->25p gewebt, Restkamm (28 % Nachbarzeile), halbe Bildrate, MPEG-4 q4', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('comb-mpeg4-q05', 'mpeg4', '-vf "scale={w2}:{h2}:flags=bicubic,tinterlace=mode=interleave_top,format=yuv444p,convolution=0 0 0 0 72 0 0 28 0:0 0 0 0 72 0 0 28 0:0 0 0 0 72 0 0 28 0:0 0 0 0 1 0 0 0 0:0.01:0.01:0.01:1,setfield=prog" -c:v mpeg4 -q:v 5 -bf 2 -b_qfactor 1.5 -b_qoffset 1 -pix_fmt yuv420p', 2, 1, '50i->25p gewebt, Restkamm (28 % Nachbarzeile), halbe Bildrate, MPEG-4 q5', 1)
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
VALUES('krumm-yadif-mpeg4-q04', 'mpeg4', '-vf "scale=trunc(iw*5/16)*2:trunc(ih*5/16)*2:flags=bicubic,tinterlace=mode=interleave_top,scale={w2}:{h2}:flags=bilinear,setfield=tff,yadif=mode=0:parity=tff" -c:v mpeg4 -q:v 4 -bf 2 -b_qfactor 1.5 -b_qoffset 1 -pix_fmt yuv420p', 2, 1, 'gewebt auf 1.25x Low-Groesse, bilinear krumm skaliert, dann yadif, halbe Bildrate, MPEG-4 q4', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('krumm-yadif-mpeg4-q05', 'mpeg4', '-vf "scale=trunc(iw*5/16)*2:trunc(ih*5/16)*2:flags=bicubic,tinterlace=mode=interleave_top,scale={w2}:{h2}:flags=bilinear,setfield=tff,yadif=mode=0:parity=tff" -c:v mpeg4 -q:v 5 -bf 2 -b_qfactor 1.5 -b_qoffset 1 -pix_fmt yuv420p', 2, 1, 'gewebt auf 1.25x Low-Groesse, bilinear krumm skaliert, dann yadif, halbe Bildrate, MPEG-4 q5', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('krumm-yadif-x264-crf18', 'h264', '-vf "scale=trunc(iw*5/16)*2:trunc(ih*5/16)*2:flags=bicubic,tinterlace=mode=interleave_top,scale={w2}:{h2}:flags=bilinear,setfield=tff,yadif=mode=0:parity=tff" -c:v libx264 -crf 18 -preset medium -pix_fmt yuv420p', 2, 1, 'gewebt auf 1.25x Low-Groesse, bilinear krumm skaliert, dann yadif, halbe Bildrate, H.264 CRF 18', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('krumm-yadif-x264-crf22', 'h264', '-vf "scale=trunc(iw*5/16)*2:trunc(ih*5/16)*2:flags=bicubic,tinterlace=mode=interleave_top,scale={w2}:{h2}:flags=bilinear,setfield=tff,yadif=mode=0:parity=tff" -c:v libx264 -crf 22 -preset medium -pix_fmt yuv420p', 2, 1, 'gewebt auf 1.25x Low-Groesse, bilinear krumm skaliert, dann yadif, halbe Bildrate, H.264 CRF 22', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('krumm-yadif-x264-crf26', 'h264', '-vf "scale=trunc(iw*5/16)*2:trunc(ih*5/16)*2:flags=bicubic,tinterlace=mode=interleave_top,scale={w2}:{h2}:flags=bilinear,setfield=tff,yadif=mode=0:parity=tff" -c:v libx264 -crf 26 -preset medium -pix_fmt yuv420p', 2, 1, 'gewebt auf 1.25x Low-Groesse, bilinear krumm skaliert, dann yadif, halbe Bildrate, H.264 CRF 26', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('krumm-blend-mpeg4-q04', 'mpeg4', '-vf "scale=trunc(iw*5/16)*2:trunc(ih*5/16)*2:flags=bicubic,tinterlace=mode=interleave_top,scale={w2}:{h2}:flags=bilinear,format=yuv444p,convolution=0 1 0 0 2 0 0 1 0:0 1 0 0 2 0 0 1 0:0 1 0 0 2 0 0 1 0:0 0 0 0 1 0 0 0 0:0.25:0.25:0.25:1" -c:v mpeg4 -q:v 4 -bf 2 -b_qfactor 1.5 -b_qoffset 1 -pix_fmt yuv420p', 2, 1, 'gewebt auf 1.25x Low-Groesse, bilinear krumm skaliert, dann Linear Blend, halbe Bildrate, MPEG-4 q4', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('krumm-blend-mpeg4-q05', 'mpeg4', '-vf "scale=trunc(iw*5/16)*2:trunc(ih*5/16)*2:flags=bicubic,tinterlace=mode=interleave_top,scale={w2}:{h2}:flags=bilinear,format=yuv444p,convolution=0 1 0 0 2 0 0 1 0:0 1 0 0 2 0 0 1 0:0 1 0 0 2 0 0 1 0:0 0 0 0 1 0 0 0 0:0.25:0.25:0.25:1" -c:v mpeg4 -q:v 5 -bf 2 -b_qfactor 1.5 -b_qoffset 1 -pix_fmt yuv420p', 2, 1, 'gewebt auf 1.25x Low-Groesse, bilinear krumm skaliert, dann Linear Blend, halbe Bildrate, MPEG-4 q5', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('krumm-blend-x264-crf18', 'h264', '-vf "scale=trunc(iw*5/16)*2:trunc(ih*5/16)*2:flags=bicubic,tinterlace=mode=interleave_top,scale={w2}:{h2}:flags=bilinear,format=yuv444p,convolution=0 1 0 0 2 0 0 1 0:0 1 0 0 2 0 0 1 0:0 1 0 0 2 0 0 1 0:0 0 0 0 1 0 0 0 0:0.25:0.25:0.25:1" -c:v libx264 -crf 18 -preset medium -pix_fmt yuv420p', 2, 1, 'gewebt auf 1.25x Low-Groesse, bilinear krumm skaliert, dann Linear Blend, halbe Bildrate, H.264 CRF 18', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('krumm-blend-x264-crf22', 'h264', '-vf "scale=trunc(iw*5/16)*2:trunc(ih*5/16)*2:flags=bicubic,tinterlace=mode=interleave_top,scale={w2}:{h2}:flags=bilinear,format=yuv444p,convolution=0 1 0 0 2 0 0 1 0:0 1 0 0 2 0 0 1 0:0 1 0 0 2 0 0 1 0:0 0 0 0 1 0 0 0 0:0.25:0.25:0.25:1" -c:v libx264 -crf 22 -preset medium -pix_fmt yuv420p', 2, 1, 'gewebt auf 1.25x Low-Groesse, bilinear krumm skaliert, dann Linear Blend, halbe Bildrate, H.264 CRF 22', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('krumm-blend-x264-crf26', 'h264', '-vf "scale=trunc(iw*5/16)*2:trunc(ih*5/16)*2:flags=bicubic,tinterlace=mode=interleave_top,scale={w2}:{h2}:flags=bilinear,format=yuv444p,convolution=0 1 0 0 2 0 0 1 0:0 1 0 0 2 0 0 1 0:0 1 0 0 2 0 0 1 0:0 0 0 0 1 0 0 0 0:0.25:0.25:0.25:1" -c:v libx264 -crf 26 -preset medium -pix_fmt yuv420p', 2, 1, 'gewebt auf 1.25x Low-Groesse, bilinear krumm skaliert, dann Linear Blend, halbe Bildrate, H.264 CRF 26', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('krumm-comb-mpeg4-q04', 'mpeg4', '-vf "scale=trunc(iw*5/16)*2:trunc(ih*5/16)*2:flags=bicubic,tinterlace=mode=interleave_top,scale={w2}:{h2}:flags=bilinear,setfield=prog" -c:v mpeg4 -q:v 4 -bf 2 -b_qfactor 1.5 -b_qoffset 1 -pix_fmt yuv420p', 2, 1, 'gewebt auf 1.25x Low-Groesse, bilinear krumm skaliert, Kamm bleibt, halbe Bildrate, MPEG-4 q4', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('krumm-comb-mpeg4-q05', 'mpeg4', '-vf "scale=trunc(iw*5/16)*2:trunc(ih*5/16)*2:flags=bicubic,tinterlace=mode=interleave_top,scale={w2}:{h2}:flags=bilinear,setfield=prog" -c:v mpeg4 -q:v 5 -bf 2 -b_qfactor 1.5 -b_qoffset 1 -pix_fmt yuv420p', 2, 1, 'gewebt auf 1.25x Low-Groesse, bilinear krumm skaliert, Kamm bleibt, halbe Bildrate, MPEG-4 q5', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('krumm-comb-x264-crf18', 'h264', '-vf "scale=trunc(iw*5/16)*2:trunc(ih*5/16)*2:flags=bicubic,tinterlace=mode=interleave_top,scale={w2}:{h2}:flags=bilinear,setfield=prog" -c:v libx264 -crf 18 -preset medium -pix_fmt yuv420p', 2, 1, 'gewebt auf 1.25x Low-Groesse, bilinear krumm skaliert, Kamm bleibt, halbe Bildrate, H.264 CRF 18', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('krumm-comb-x264-crf22', 'h264', '-vf "scale=trunc(iw*5/16)*2:trunc(ih*5/16)*2:flags=bicubic,tinterlace=mode=interleave_top,scale={w2}:{h2}:flags=bilinear,setfield=prog" -c:v libx264 -crf 22 -preset medium -pix_fmt yuv420p', 2, 1, 'gewebt auf 1.25x Low-Groesse, bilinear krumm skaliert, Kamm bleibt, halbe Bildrate, H.264 CRF 22', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
INSERT INTO degrade_presets(name, codec, ffmpeg_args, frame_ratio_num, frame_ratio_den, description, enabled)
VALUES('krumm-comb-x264-crf26', 'h264', '-vf "scale=trunc(iw*5/16)*2:trunc(ih*5/16)*2:flags=bicubic,tinterlace=mode=interleave_top,scale={w2}:{h2}:flags=bilinear,setfield=prog" -c:v libx264 -crf 26 -preset medium -pix_fmt yuv420p', 2, 1, 'gewebt auf 1.25x Low-Groesse, bilinear krumm skaliert, Kamm bleibt, halbe Bildrate, H.264 CRF 26', 1)
ON CONFLICT(name) DO UPDATE SET codec = excluded.codec, ffmpeg_args = excluded.ffmpeg_args,
    frame_ratio_num = excluded.frame_ratio_num, frame_ratio_den = excluded.frame_ratio_den, description = excluded.description;
COMMIT;
