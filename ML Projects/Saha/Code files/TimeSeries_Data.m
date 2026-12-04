function [Input, Output, tIdx] = TimeSeries_Data(x, delays)
%TIMESERIES_DATA  Build input/output matrices for time-series prediction.
%   [Input, Output, tIdx] = TimeSeries_Data(x, delays)
%   Model: x(t) = g( x(t-delays(1)), x(t-delays(2)), ..., x(t-delays(n)) )
%
%   x      : time series (row or column vector), length T
%   delays : vector of positive integer delays, e.g. [6 12 18 24]
%
%   Input  : (T - max(delays)) x n matrix, column j holds x(t - delays(j))
%   Output : (T - max(delays)) x 1 vector holding x(t)
%   tIdx   : time index t of every row (useful for plotting)
%
%   Example: x(t) = g(x(t-3), x(t-6)) with x = x(1..T) gives rows for
%   t = 7..T (MATLAB indexing starts at 1, so x(1) plays the role of x_0).

    x      = x(:);
    delays = round(delays(:)');          % row vector
    T      = numel(x);

    if isempty(delays) || any(delays < 1)
        error('TimeSeries_Data:delays', 'Delays must be positive integers.');
    end
    maxD = max(delays);
    if maxD >= T
        error('TimeSeries_Data:length', ...
              'Largest delay (%d) must be smaller than the series length (%d).', maxD, T);
    end

    tIdx   = (maxD+1 : T)';                % first predictable instant is maxD+1
    Input  = x(tIdx - delays);             % implicit expansion: (T-maxD) x n
    Output = x(tIdx);
end
