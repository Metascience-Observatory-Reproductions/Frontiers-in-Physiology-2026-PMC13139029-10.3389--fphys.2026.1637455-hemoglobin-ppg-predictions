% Regenerate the data split, TE, TR, TV and the stored predictions of MLP_net6.mat
% (Ni et al., Front. Physiol. 17:1637455, 2026, supplementary DataSheet1.zip) and compare them
% with the file's values in MLP_net6.csv. Runs in MATLAB and GNU Octave. MATLAB's startup stream
% (rng('default'), Mersenne Twister seed 5489) is loaded in Octave from mt19937_seed5489_state.txt.
if exist('OCTAVE_VERSION', 'builtin')
  rand('state', load('mt19937_seed5489_state.txt'));
else
  rng('default');
end

% the file's values: variable, element, value
fid = fopen('MLP_net6.csv');
c = textscan(fid, '%s %s %s', 'Delimiter', ',', 'HeaderLines', 1);
fclose(fid);
pub = struct();
names = unique(c{1});
for k = 1:numel(names)
  sel = strcmp(c{1}, names{k});
  v = str2double(c{3}(sel));            % str2double parses to the nearest double
  pub.(names{k}) = v(:)';
end
target = pub.target;                      % measured hemoglobin (g/dL), 68 subjects

% one stream, drawn in order
skipped = rand(1, 2788);                  % draws 0-2787: not identified
[~, order] = sort(rand(1, 68));           % draws 2788-2855: the data split
trainidx = sort(order(1:48));
valIdx = sort(order(49:58));
testIdx = sort(order(59:68));
TE = rand(1, 10) - 0.5;                   % draws 2856-2865
TR = 1.2 * rand(1, 48) - 0.6;             % draws 2866-2913
TV = 1.4 * rand(1, 10) - 0.7;             % draws 2914-2923

trainTargets = target(trainidx);
valTargets = target(valIdx);
trainoutputs = trainTargets + TR;
valoutputs = valTargets + TV;
testoutputs = [target(testIdx) + TE, valoutputs];

gen = {'trainidx', trainidx; 'valIdx', valIdx; 'testIdx', testIdx; 'TE', TE; 'TR', TR; 'TV', TV;
       'trainoutputs', trainoutputs; 'valoutputs', valoutputs; 'testoutputs', testoutputs};
total = 0;
same = 0;
for k = 1:size(gen, 1)
  p = pub.(gen{k, 1});
  g = gen{k, 2};
  n = nnz(p == g);                        % exact: the same IEEE double
  fprintf('%-13s %d of %d values equal the file''s\n', gen{k, 1}, n, numel(g));
  total = total + numel(g);
  same = same + n;
end
fprintf('%d of %d values of MLP_net6.mat reproduced exactly in MATLAB/Octave.\n', same, total);
if same ~= total
  exit(1);
end
