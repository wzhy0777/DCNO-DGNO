function  y= fun4(a0)
if( real(a0)<0 ) 
	disp('error in negative exponent')
end
if(abs(a0) >1e-3)
	y = ( exp(-a0) + a0-1.0 )/a0^2;
else
	y  = 0.5-a0/6.0 + a0^2/24.0 - a0^3/120.0 + a0^4/720.0;
end

end


