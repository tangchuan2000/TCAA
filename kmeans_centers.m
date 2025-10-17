function C = kmeans_centers(X, m, seed)
    if nargin<3, seed=0; end
    rng(seed); 
    [~, C] = kmeans(X, m, 'Replicates',10, 'MaxIter',300);
end