function  y= fun5(a0)
if( real(a0)<0 ) 
	disp('error in negative exponent')
end
if(abs(a0) >1e-3)
	y = (-(1.0+a0)*exp(-a0)+1.0 )/a0^2;  
else
	y  = 0.5 -a0/3.0 + a0^2/8.0 -a0^3/30 + a0^4/144.0;
end

end


