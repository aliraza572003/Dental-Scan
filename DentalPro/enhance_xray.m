function enhance_xray(inFile, outFile)
% Median filter + light CLAHE
I = imread(inFile);
if size(I, 3) >= 3, I = rgb2gray(I(:, :, 1:3)); end
I = medfilt2(I, [3 3], 'symmetric');
I = adapthisteq(I, 'ClipLimit', 0.005);
imwrite(I, outFile);
end
