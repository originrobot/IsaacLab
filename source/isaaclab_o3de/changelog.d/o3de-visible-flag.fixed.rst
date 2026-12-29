* Fixed every O3DE state record carrying ``flags == 0``: published objects now set
  ``FLAG_VISIBLE``, so the O3DE side can honor the visibility bit.
