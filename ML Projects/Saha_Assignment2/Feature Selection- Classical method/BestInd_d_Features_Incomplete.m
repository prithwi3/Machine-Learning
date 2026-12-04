
function [Index, Error] = BestInd_d_Features_Incomplete(d, Objective, Data)
% Best Individual d Feature Selection
%
% Inputs:
%   d         - Number of features to select
%   Objective - Function handle that evaluates a feature-selection vector
%   Data      - Structure containing Data.Input
%
% Outputs:
%   Index - Binary row vector of selected features
%   Error - Row vector of individual feature errors

% Extract input data
Input = Data.Input;
NumFeatures = size(Input, 1);

% Validate the requested number of features
if ~isscalar(d) || ~isnumeric(d) || ...
        ~isfinite(d) || d ~= floor(d) || ...
        d < 1 || d > NumFeatures
    error('d must be an integer between 1 and NumFeatures.');
end

% STEP 1: Evaluate one feature at a time
Error = zeros(1, NumFeatures);

for i = 1:NumFeatures

    % Create a binary vector selecting only feature i
    SingleFeature = zeros(1, NumFeatures);
    SingleFeature(i) = 1;

    % Evaluate the ANN objective for this feature
    Error(i) = Objective(SingleFeature);

end

% STEP 2: Sort errors from smallest to largest
[~, SortedFeatures] = sort(Error, 'ascend');

% STEP 3: Select the d features with the lowest errors
Index = zeros(1, NumFeatures);
Index(SortedFeatures(1:d)) = 1;

end